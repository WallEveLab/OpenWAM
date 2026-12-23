"""YAM+Sharpa reader with ``sampling: atomic``: anchors, action bound, hold / pad, prompts, future clamp, config checks."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from omegaconf import OmegaConf
from PIL import Image

from openwam.config.resolve import _check_sampling
from openwam.dataloader.registry import build_dataset
from openwam.dataloader.utils.atomic_labels import ATOMIC_STEPS_FILE
from tests.dataloader.test_yam_sharpa import CAM_COLORS, _cfg, _mock_decoder, _write_source

FPS = 20.0
K = 8  # action chunk of these tests (num_frames 9)
# Two episodes: ep 0 = success [0, 20), success [20, 45), fail [45, 60); ep 1 = success [5, 30), rest unlabeled.
LENGTHS = [60, 50]
STEPS = [(0, 0, 20, "success"), (0, 20, 45, "success"), (0, 45, 60, "fail"), (1, 5, 30, "success")]


def _texts(episode: int, first: int, outcome: str) -> dict:
    """Returns: level1..4 texts naming their step (a fail step keeps only level1, like the real labels)."""
    texts = {f"level{i}": f"L{i} ep{episode} @{first}" for i in (1, 2, 3, 4)}
    return texts if outcome == "success" else {**texts, "level2": None, "level3": None, "level4": None}


def _write_labels(root, steps=STEPS) -> None:
    """Write ``steps`` [(episode, first, end, outcome)] as ``meta/atomic_steps.parquet`` of the source at ``root``."""
    rows = [
        {"episode_index": e, "from_timestamp": a / FPS, "to_timestamp": b / FPS, "outcome": o, **_texts(e, a, o)}
        for e, a, b, o in steps
    ]
    pq.write_table(pa.Table.from_pylist(rows), root / ATOMIC_STEPS_FILE)


def _rules(**overrides) -> dict:
    """Returns: a valid atomic_sampling block (min_remaining 1, transition 3, hold to 6 of K=8), some keys replaced."""
    rules = {
        "min_remaining_frames": 1,
        "transition_frames": 3,
        "min_step_actions": 6,
        "text_mode_probabilities": {"goal_and_step": 0.4, "step": 0.4, "goal": 0.2},
        "level_probabilities": [0.5, 0.5, 0.0, 0.0],
        "require_all_episodes_labeled": False,
    }
    return {**rules, **overrides}


def _atomic_cfg(root, **rules):
    """Returns: dataloader config over the source at ``root`` with atomic sampling and the given rule overrides."""
    return _cfg(
        {"a": (root, 1.0)},
        num_frames=K + 1,
        future_offsets=[4, 8],
        sampling="atomic",
        atomic_sampling=_rules(**rules),
    )


@pytest.fixture
def labeled(tmp_path):
    root = tmp_path / "a"
    _write_source(root, LENGTHS)
    _write_labels(root)
    return root


def _reader(ds):
    """ds: single-source mixture. Returns: its reader."""
    return ds.datasets[0]


def test_anchors_are_the_success_step_frames(labeled):
    # min_remaining 1: every frame of a success step anchors; fail and unlabeled frames never do.
    ds = build_dataset(_atomic_cfg(labeled), "train")
    assert len(ds) == 20 + 25 + 25
    table = _reader(ds)._windows._table
    assert set(table.frame[table.episode_index == 0].tolist()) == set(range(45))
    assert set(table.frame[table.episode_index == 1].tolist()) == set(range(5, 30))
    # Transition: step [0, 20) may read 3 frames into the next success step; [20, 45) stops at the fail step.
    bound = dict(zip(zip(table.episode_index.tolist(), table.frame.tolist()), table.action_end_frame.tolist()))
    assert bound[(0, 0)] == 23 and bound[(0, 30)] == 45 and bound[(1, 10)] == 30


@pytest.mark.parametrize("mode", ["goal", "step"])
def test_targets_stop_at_the_bound_then_hold_or_pad(labeled, mode):
    probabilities = {"goal_and_step": 0.0, "step": 0.0, "goal": 0.0, mode: 1.0}
    ds = build_dataset(_atomic_cfg(labeled, text_mode_probabilities=probabilities), "train")
    reader = _reader(ds)
    table = reader._windows._table
    with _mock_decoder():
        for i in range(len(reader)):
            s = reader.sample(i, np.random.default_rng(i))
            action, mask = np.asarray(s["action"]), np.asarray(s["action_mask"])
            n_real = min(K, int(table.action_end_frame[i] - table.frame[i]))
            # goal: real targets only; step: the last real one repeated up to min_step_actions (6).
            n_valid = n_real if mode == "goal" else max(n_real, 6)
            assert mask[:n_valid].any(-1).all() and not mask[n_valid:].any(), i
            assert not action[n_valid:].any(), i
            assert (action[n_real:n_valid] == action[n_real - 1]).all(), i


def test_real_targets_equal_the_episode_window_at_the_same_frame(labeled):
    # Behavior oracle: the whole-episode reader (already covered by the representation tests) at frame t.
    atomic = _reader(build_dataset(_atomic_cfg(labeled), "train"))
    episode = _reader(build_dataset(_cfg({"a": (labeled, 1.0)}, num_frames=K + 1, future_offsets=[4, 8]), "train"))
    table = atomic._windows._table
    with _mock_decoder():
        for i in range(len(atomic)):
            ep, t = int(table.episode_index[i]), int(table.frame[i])
            if t + K + 1 > LENGTHS[ep]:
                continue  # no whole-episode window at this frame
            a = atomic.sample(i, np.random.default_rng(0))
            b = episode.sample(int(episode._cum_n_starts[ep]) + t, np.random.default_rng(0))
            n_real = min(K, int(table.action_end_frame[i]) - t)
            assert np.array_equal(np.asarray(a["action"])[:n_real], np.asarray(b["action"])[:n_real])
            assert np.array_equal(np.asarray(a["proprio"]), np.asarray(b["proprio"]))


def test_prompts_are_drawn_and_all_prompts_is_exact(labeled):
    ds = build_dataset(_atomic_cfg(labeled), "train")
    reader = _reader(ds)
    drawn = set()
    with _mock_decoder():
        for idx in range(3000):
            drawn.add(ds[idx % len(ds)]["prompt"])
    # Anchored success steps x levels 1-2 (p > 0) x the step forms, plus the goal.
    goal = "pick cup"
    steps = [(0, 0), (0, 20), (1, 5)]
    want = {goal}
    for e, a in steps:
        for lv in (1, 2):
            text = f"L{lv} ep{e} @{a}"
            want |= {text, f"GOAL: {goal} STEP: {text}"}
    assert set(reader.all_prompts()) == want == drawn


def test_future_frames_inside_the_episode_are_not_clamped(labeled):
    reader = _reader(build_dataset(_atomic_cfg(labeled), "train"))
    table = reader._windows._table
    requested = []

    def fake(path, frame_indices, h, w):
        requested.append(list(frame_indices))
        cam = next(c for c in CAM_COLORS if c in str(path))
        return [Image.new("RGB", (w, h), CAM_COLORS[cam]) for _ in frame_indices]

    # Last anchor of episode 0 (t = 44): the future rows 48, 52 exist (episode of 60), read as they are.
    i = int(np.flatnonzero((table.episode_index == 0) & (table.frame == 44))[0])
    with patch("openwam.dataloader.yam_sharpa._decode_video_frames", side_effect=fake):
        reader.sample(i, np.random.default_rng(0))
    assert requested[0] == [44, 48, 52]


def test_future_frames_past_the_episode_repeat_its_last_frame(tmp_path):
    root = tmp_path / "a"
    _write_source(root, [30])
    _write_labels(root, [(0, 0, 30, "success")])
    reader = _reader(build_dataset(_atomic_cfg(root), "train"))
    requested = []

    def fake(path, frame_indices, h, w):
        requested.append(list(frame_indices))
        return [Image.new("RGB", (w, h)) for _ in frame_indices]

    # Anchor t = 27: future rows 31 and 35 do not exist -> both read the last frame, 29.
    with patch("openwam.dataloader.yam_sharpa._decode_video_frames", side_effect=fake):
        s = reader.sample(27, np.random.default_rng(0))
    assert requested[0] == [27, 29, 29]
    # Goal or step, 3 real targets (27, 28, 29): the bound is the episode end.
    assert np.asarray(s["action_mask"]).any(-1)[:3].all()


def test_unlabeled_episode_raises_when_every_episode_must_be_labeled(labeled):
    _write_labels(labeled, [s for s in STEPS if s[0] == 0])
    with pytest.raises(ValueError, match="1 of 2 episodes have no atomic labels"):
        build_dataset(_atomic_cfg(labeled, require_all_episodes_labeled=True), "train")
    assert len(build_dataset(_atomic_cfg(labeled), "train")) == 45


def test_atomic_is_train_only(labeled):
    with pytest.raises(ValueError, match="train-only"):
        build_dataset(_atomic_cfg(labeled), "val")


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"sampling": "atomc"}, "must be one of"),
        ({"sampling": "episode", "atomic_sampling": _rules()}, "must be null"),
        ({"sampling": "atomic", "atomic_sampling": None}, "needs the dataloader.atomic_sampling block"),
        ({"sampling": "atomic", "atomic_sampling": _rules(min_step_actions=9)}, "exceeds the action chunk"),
        ({"sampling": "atomic", "atomic_sampling": _rules(), "window_stride": 2}, "window_stride must be 1"),
        ({"sampling": "atomic", "atomic_sampling": _rules(min_remaining_frames=0)}, "min_remaining_frames"),
    ],
)
def test_resolve_rejects_bad_sampling_config(overrides, message):
    dl = OmegaConf.create({"num_frames": K + 1, "window_stride": 1, "sampling": "episode", "atomic_sampling": None})
    dl = OmegaConf.merge(dl, overrides)
    with pytest.raises(ValueError, match=message):
        _check_sampling(dl)


def test_resolve_accepts_both_modes():
    base = {"num_frames": K + 1, "window_stride": 1}
    _check_sampling(OmegaConf.create({**base, "sampling": "episode", "atomic_sampling": None}))
    _check_sampling(OmegaConf.create({**base, "sampling": "atomic", "atomic_sampling": _rules()}))
