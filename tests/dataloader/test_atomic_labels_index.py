"""Atomic label reader + anchor table on small hand-written label tables (ported from egosteer test_atomic_index)."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from openwam.dataloader.utils.atomic_labels import ATOMIC_STEPS_FILE, build_anchor_table, read_atomic_steps

FPS = 20.0
TEXTS = {f"level{i}": f"text {i}" for i in (1, 2, 3, 4)}


def write_labels(root, rows):
    """Write ``rows`` (list of dicts: episode_index, from_timestamp, to_timestamp, outcome, level1..4) as the label table.

    Args: root pathlib.Path dataset root; rows list[dict]. Returns: None.
    """
    path = root / ATOMIC_STEPS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def step(episode, start_frame, end_frame, outcome="success", **overrides):
    """Returns: dict, one label row covering frames [start_frame, end_frame) at 20 fps."""
    texts = TEXTS if outcome == "success" else {**TEXTS, "level2": None, "level3": None, "level4": None}
    return {
        "episode_index": episode, "from_timestamp": start_frame / FPS, "to_timestamp": end_frame / FPS,
        "outcome": outcome, **texts, **overrides,
    }


def anchors_of(table, episode):
    """Returns: list of (frame, action_end_frame) of one episode, in table order."""
    keep = table.episode_index == episode
    return list(zip(table.frame[keep].tolist(), table.action_end_frame[keep].tolist()))


def build(tmp_path, rows, lengths, min_remaining_frames=16, transition_frames=10):
    """Write rows, read them back and build the anchor table. Returns: (AtomicSteps, AnchorTable)."""
    write_labels(tmp_path, rows)
    steps = read_atomic_steps(tmp_path, FPS, lengths)
    table = build_anchor_table(steps, min_remaining_frames, transition_frames)
    return steps, table


def test_anchor_needs_min_remaining_frames_inside_a_success_step(tmp_path):
    # 15 frames: no anchor. 16 frames: exactly the first frame. 18 frames: the first three.
    rows = [step(0, 0, 15), step(1, 0, 16), step(2, 4, 22)]
    _, table = build(tmp_path, rows, {0: 100, 1: 100, 2: 100})
    assert anchors_of(table, 0) == []
    assert [frame for frame, _ in anchors_of(table, 1)] == [0]
    assert [frame for frame, _ in anchors_of(table, 2)] == [4, 5, 6]


def test_fail_steps_are_never_anchors(tmp_path):
    rows = [step(0, 0, 40, outcome="fail"), step(0, 40, 60)]
    _, table = build(tmp_path, rows, {0: 100})
    assert [frame for frame, _ in anchors_of(table, 0)] == [40, 41, 42, 43, 44]


def test_action_bound_extends_into_the_next_success_step(tmp_path):
    _, table = build(tmp_path, [step(0, 0, 20), step(0, 20, 60)], {0: 100})
    assert {action_end for frame, action_end in anchors_of(table, 0) if frame < 20} == {30}


def test_action_bound_stops_at_a_short_next_step_end_only_if_the_run_ends_there(tmp_path):
    # Next step has 4 frames and is followed by a gap: the run ends at 24, before 20 + 10.
    _, table = build(tmp_path, [step(0, 0, 20), step(0, 20, 24), step(0, 30, 60)], {0: 100})
    assert {action_end for frame, action_end in anchors_of(table, 0) if frame < 20} == {24}
    # Without the gap the run continues through the short step, so the full 10 frames are allowed.
    _, table = build(tmp_path, [step(0, 0, 20), step(0, 20, 24), step(0, 24, 60)], {0: 100})
    assert {action_end for frame, action_end in anchors_of(table, 0) if frame < 20} == {30}


@pytest.mark.parametrize("following", [
    [step(0, 20, 60, outcome="fail")],    # next step failed
    [step(0, 25, 60)],                    # unlabeled gap before the next step
    [],                                   # last step of the episode
    [step(1, 20, 60)],                    # next row belongs to another episode
])
def test_action_bound_never_leaves_the_success_run(tmp_path, following):
    _, table = build(tmp_path, [step(0, 0, 20), *following], {0: 100, 1: 100})
    assert {action_end for frame, action_end in anchors_of(table, 0) if frame < 20} == {20}


def test_transition_zero_keeps_the_step_end(tmp_path):
    _, table = build(tmp_path, [step(0, 0, 20), step(0, 20, 60)], {0: 100}, transition_frames=0)
    assert {action_end for frame, action_end in anchors_of(table, 0) if frame < 20} == {20}
    assert {action_end for frame, action_end in anchors_of(table, 0) if frame >= 20} == {60}


def test_rows_are_sorted_and_texts_follow_their_step(tmp_path):
    rows = [step(3, 40, 80, level1="late"), step(3, 0, 40, level1="early"), step(1, 0, 20, level1="other")]
    steps, table = build(tmp_path, rows, {1: 100, 3: 100})
    assert steps.episode_index.tolist() == [1, 3, 3] and steps.first_frame.tolist() == [0, 0, 40]
    assert [texts[0] for texts in steps.level_texts] == ["other", "early", "late"]
    # Anchor at frame 50 of episode 3 points at the "late" step.
    row = int(np.flatnonzero((table.episode_index == 3) & (table.frame == 50))[0])
    assert steps.level_texts[int(table.step_row[row])][0] == "late"


def test_table_arrays_are_read_only(tmp_path):
    _, table = build(tmp_path, [step(0, 0, 40)], {0: 100})
    with pytest.raises(ValueError):
        table.frame[0] = 5


@pytest.mark.parametrize("rows, message", [
    ([step(0, 0, 40), step(0, 30, 60)], "overlaps"),
    ([step(0, 0, 120)], "not inside the episode"),
    ([step(0, 20, 20)], "not inside the episode"),
    ([step(7, 0, 40)], "not in the dataset split"),
    ([step(0, 0, 40, outcome="unclear")], "outcome must be"),
    ([step(0, 0, 40, from_timestamp=0.02)], "frame grid"),
    ([step(0, 0, 40, level3=None)], "no level3 text"),
    ([step(0, 0, 40, level1="  ")], "no level1 text"),
])
def test_bad_labels_raise(tmp_path, rows, message):
    write_labels(tmp_path, rows)
    with pytest.raises(ValueError, match=message):
        read_atomic_steps(tmp_path, FPS, {0: 100})


def test_missing_file_and_missing_column_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_atomic_steps(tmp_path, FPS, {0: 100})
    row = step(0, 0, 40)
    del row["level4"]
    write_labels(tmp_path, [row])
    with pytest.raises(ValueError, match="missing columns"):
        read_atomic_steps(tmp_path, FPS, {0: 100})
