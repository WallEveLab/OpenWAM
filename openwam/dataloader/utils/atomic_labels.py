"""Atomic-episode labels of a LeRobot dataset: the step table, the frames that may anchor a window, the instruction.

Ported from egosteer (``src/dataset/lerobot/atomic_index.py`` + ``atomic_text.py``, 2026-12 working tree, i.e. the
``transition_frames`` semantics: every instruction form shares one action bound).

An episode is cut into atomic episodes ("steps"): one row of ``meta/atomic_steps.parquet`` per step, with a
half-open frame range, a success / fail outcome and four instruction texts (level1 .. level4, coarse to fine).
Everything here is a pure function of the label table and the sampling config; the only randomness is the
per-sample Generator handed to :func:`draw_text_choice`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

# Fixed by the dataset layout, like meta/episodes: the label table lives inside the dataset's own meta/.
ATOMIC_STEPS_FILE = "meta/atomic_steps.parquet"
# Instruction text columns, coarse to fine.
LEVEL_COLUMNS = ("level1", "level2", "level3", "level4")
NUM_LEVELS = len(LEVEL_COLUMNS)
# Columns this module reads; the table may hold more (per-hand verbs, confidences, ...).
REQUIRED_COLUMNS = ("episode_index", "from_timestamp", "to_timestamp", "outcome", *LEVEL_COLUMNS)
# The only legal values of the row-level outcome column.
OUTCOME_SUCCESS, OUTCOME_FAIL = "success", "fail"
# A timestamp must sit within this many frames of the frame grid.
FRAME_GRID_TOLERANCE = 1e-3
# Probabilities must sum to 1 within this tolerance.
PROBABILITY_SUM_TOLERANCE = 1e-9


# ----- step table + anchors -------------------------------------------------------------------------------


@dataclass(frozen=True)
class AtomicSteps:
    """Validated step rows of one dataset, sorted by (episode_index, first_frame). S = number of steps."""

    episode_index: np.ndarray  # (S,) int64 episode the step belongs to
    first_frame: np.ndarray  # (S,) int64 first frame of the step (inclusive)
    end_frame: np.ndarray  # (S,) int64 end frame of the step (exclusive)
    is_success: np.ndarray  # (S,) bool row-level outcome == success
    level_texts: tuple  # S tuples of 4 str (level1..level4); a fail step may hold None for a level


@dataclass(frozen=True)
class AnchorTable:
    """Every frame that may anchor a training window, sorted by (episode_index, frame). A = number of anchors."""

    episode_index: np.ndarray  # (A,) int64 episode of the anchor
    frame: np.ndarray  # (A,) int64 anchor frame inside the episode
    step_row: np.ndarray  # (A,) int64 row in AtomicSteps of the step holding the anchor
    action_end_frame: np.ndarray  # (A,) int64 exclusive action bound: step end + the transition frames allowed


def _read_only(values, dtype) -> np.ndarray:
    """values: array-like; dtype: numpy dtype. Returns: 1-D contiguous array of that dtype that cannot be written."""
    array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
    array.setflags(write=False)
    return array


def read_atomic_steps(dataset_root, fps: float, episode_lengths: Mapping) -> AtomicSteps:
    """Read and validate ``<dataset_root>/meta/atomic_steps.parquet``.

    Args:
        dataset_root: path of the dataset root (the directory holding meta/, data/, videos/).
        fps: float frame rate of the dataset (info.json), turns timestamps into frames.
        episode_lengths: dict episode_index -> number of frames, for every episode of the split.

    Returns:
        AtomicSteps sorted by (episode_index, first_frame).

    Raises:
        FileNotFoundError: the label table is missing.
        ValueError: a missing column, an unknown outcome, an off-grid / empty / overlapping / out-of-episode
            step, or a success step without all four texts. The message names the file and the table row.
    """
    path = Path(dataset_root) / ATOMIC_STEPS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"atomic labels not found: {path}")
    missing = [name for name in REQUIRED_COLUMNS if name not in pq.read_schema(path).names]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    columns = pq.read_table(path, columns=list(REQUIRED_COLUMNS)).to_pydict()
    num_rows = len(columns["episode_index"])
    if num_rows == 0:
        raise ValueError(f"{path}: the label table is empty")

    def fail(row, message):
        # One error format for every rule: file, original table row, episode, what is wrong.
        raise ValueError(f"{path} row {row} (episode {columns['episode_index'][row]}): {message}")

    first_frame = np.zeros(num_rows, dtype=np.int64)
    end_frame = np.zeros(num_rows, dtype=np.int64)
    for row in range(num_rows):
        episode = columns["episode_index"][row]
        if episode not in episode_lengths:
            fail(row, "episode is not in the dataset split")
        outcome = columns["outcome"][row]
        if outcome not in (OUTCOME_SUCCESS, OUTCOME_FAIL):
            fail(row, f"outcome must be '{OUTCOME_SUCCESS}' or '{OUTCOME_FAIL}', got {outcome!r}")
        # Timestamps are seconds from the episode start; frame = t * fps must be an integer.
        frames = []
        for name in ("from_timestamp", "to_timestamp"):
            position = float(columns[name][row]) * fps
            if not np.isfinite(position) or abs(position - round(position)) > FRAME_GRID_TOLERANCE:
                fail(row, f"{name}={columns[name][row]} is not on the {fps} fps frame grid")
            frames.append(int(round(position)))
        first_frame[row], end_frame[row] = frames
        if not 0 <= frames[0] < frames[1] <= episode_lengths[episode]:
            fail(row, f"frames [{frames[0]}, {frames[1]}) are not inside the episode of {episode_lengths[episode]} frames")
        if outcome == OUTCOME_SUCCESS:
            for name in LEVEL_COLUMNS:
                text = columns[name][row]
                if not isinstance(text, str) or not text.strip():
                    fail(row, f"success step has no {name} text")

    # Sort by (episode, first frame); steps of one episode must not overlap.
    episode_index = np.asarray(columns["episode_index"], dtype=np.int64)
    order = np.lexsort((first_frame, episode_index))
    for previous, current in zip(order[:-1], order[1:]):
        if episode_index[previous] == episode_index[current] and first_frame[current] < end_frame[previous]:
            fail(int(current), f"overlaps the step of row {int(previous)}")
    return AtomicSteps(
        episode_index=_read_only(episode_index[order], np.int64),
        first_frame=_read_only(first_frame[order], np.int64),
        end_frame=_read_only(end_frame[order], np.int64),
        is_success=_read_only([columns["outcome"][row] == OUTCOME_SUCCESS for row in order], bool),
        level_texts=tuple(tuple(columns[name][row] for name in LEVEL_COLUMNS) for row in order),
    )


def success_run_end_frames(episode_index, first_frame, end_frame, is_success) -> np.ndarray:
    """End frame of the unbroken run of success steps that starts at each step.

    A run continues into the next step when it is in the same episode, starts exactly where this step ends (no
    unlabeled gap) and is a success. A fail step is a run of its own.

    Args:
        episode_index / first_frame / end_frame: (S,) int64; is_success: (S,) bool; rows sorted by
            (episode_index, first_frame).

    Returns:
        (S,) int64 exclusive end frame of the run starting at each step.
    """
    run_end = np.array(end_frame, dtype=np.int64)
    # Walk backwards so each step can take over the run end of its successor.
    for step in range(len(run_end) - 2, -1, -1):
        following = step + 1
        continues = (
            is_success[step]
            and is_success[following]
            and episode_index[step] == episode_index[following]
            and first_frame[following] == end_frame[step]
        )
        if continues:
            run_end[step] = run_end[following]
    return run_end


def build_anchor_table(steps: AtomicSteps, min_remaining_frames: int, transition_frames: int) -> AnchorTable:
    """List every frame that may anchor a training window, with its action bound.

    A frame n of a step [first, end) is an anchor when the step is a success and ``end - n >=
    min_remaining_frames``.

    Args:
        steps: AtomicSteps (sorted, non-overlapping).
        min_remaining_frames: int >= 1, frames from the anchor (inclusive) to the step end an anchor needs.
        transition_frames: int >= 0, frames past the step end a window may take as action targets (the start of
            the next step); never past the unbroken run of success steps the anchor's step starts.

    Returns:
        AnchorTable with A rows sorted by (episode_index, frame).
    """
    run_end = success_run_end_frames(steps.episode_index, steps.first_frame, steps.end_frame, steps.is_success)
    parts = {name: [] for name in ("episode_index", "frame", "step_row", "action_end_frame")}
    for step in range(len(steps.episode_index)):
        # Last anchor is the frame that still has exactly min_remaining_frames frames left in the step.
        first, end = int(steps.first_frame[step]), int(steps.end_frame[step])
        num_anchors = end - first - min_remaining_frames + 1
        if not steps.is_success[step] or num_anchors <= 0:
            continue
        # Step end plus the transition frames, cut where the success run ends (fail step, gap, episode end).
        action_end = min(end + transition_frames, int(run_end[step]))
        parts["episode_index"].append(np.full(num_anchors, steps.episode_index[step], dtype=np.int64))
        parts["frame"].append(first + np.arange(num_anchors, dtype=np.int64))
        parts["step_row"].append(np.full(num_anchors, step, dtype=np.int64))
        parts["action_end_frame"].append(np.full(num_anchors, action_end, dtype=np.int64))
    # Steps are sorted and do not overlap, so concatenation keeps (episode, frame) order.
    return AnchorTable(
        **{
            name: _read_only(np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int64), np.int64)
            for name, chunks in parts.items()
        }
    )


# ----- sampling config + instruction ----------------------------------------------------------------------


class TextMode(Enum):
    """Which instruction a sample gets; the value is the yaml key."""

    GOAL_AND_STEP = "goal_and_step"  # "GOAL: <main task goal> STEP: <step text>"
    STEP = "step"  # "<step text>"
    GOAL = "goal"  # "<main task goal>"


def _validated_probabilities(values, count: int, name: str) -> tuple:
    """values: sequence of numbers; count: expected length; name: key for errors. Returns: tuple of float, sum 1."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or len(values) != count:
        raise ValueError(f"atomic_sampling.{name} must be a list of {count} probabilities, got {values!r}")
    probabilities = tuple(float(value) for value in values)
    if any(not 0.0 <= value <= 1.0 for value in probabilities):
        raise ValueError(f"atomic_sampling.{name}: every probability must be in [0, 1], got {probabilities}")
    if abs(sum(probabilities) - 1.0) > PROBABILITY_SUM_TOLERANCE:
        raise ValueError(f"atomic_sampling.{name} must sum to 1, got {probabilities} (sum {sum(probabilities)})")
    return probabilities


@dataclass(frozen=True)
class AtomicSamplingConfig:
    """Sampling rules of the atomic dataset (yaml ``dataloader.atomic_sampling``); every field required, checked here."""

    # Frames from the anchor (inclusive) to its step end that an anchor needs; int >= 1.
    min_remaining_frames: int
    # Frames past the step end a window of any text form may take as targets; int >= 0 (0 = never cross the end).
    transition_frames: int
    # Targets a window whose instruction names the step always has; int >= min_remaining_frames. Fewer real targets
    # before the action bound repeat the last one (= hold that pose) up to this count; goal-only windows never.
    min_step_actions: int
    # Probability of each TextMode, keyed by TextMode value; exactly the three keys, sum 1.
    text_mode_probabilities: Mapping
    # Probability of level1 .. level4 when a step text is used; 4 values, sum 1.
    level_probabilities: Sequence
    # True: raise when an episode of the split has no step rows; False: such episodes have no anchors.
    require_all_episodes_labeled: bool

    def __post_init__(self):
        for name in ("min_remaining_frames", "transition_frames", "min_step_actions"):
            value = getattr(self, name)
            # bool is an int subclass; a yaml `true` here is a mistake, not a frame count.
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"atomic_sampling.{name} must be an int, got {value!r}")
        if self.min_remaining_frames < 1:
            raise ValueError(f"atomic_sampling.min_remaining_frames must be >= 1, got {self.min_remaining_frames}")
        if self.transition_frames < 0:
            raise ValueError(f"atomic_sampling.transition_frames must be >= 0, got {self.transition_frames}")
        # Every anchor has at least min_remaining_frames real targets, so a smaller value could never apply.
        if self.min_step_actions < self.min_remaining_frames:
            raise ValueError(
                f"atomic_sampling.min_step_actions must be >= min_remaining_frames ({self.min_remaining_frames}), "
                f"got {self.min_step_actions}"
            )
        if not isinstance(self.require_all_episodes_labeled, bool):
            raise ValueError(
                "atomic_sampling.require_all_episodes_labeled must be a bool, "
                f"got {self.require_all_episodes_labeled!r}"
            )
        modes = self.text_mode_probabilities
        expected = {mode.value for mode in TextMode}
        if not isinstance(modes, Mapping) or set(modes) != expected:
            raise ValueError(f"atomic_sampling.text_mode_probabilities must have exactly the keys {sorted(expected)}")
        # Store plain immutable values in TextMode order, whatever mapping / list type the config loader passed.
        ordered = _validated_probabilities(
            [modes[mode.value] for mode in TextMode], len(TextMode), "text_mode_probabilities"
        )
        object.__setattr__(self, "text_mode_probabilities", {mode.value: p for mode, p in zip(TextMode, ordered)})
        object.__setattr__(
            self, "level_probabilities", _validated_probabilities(self.level_probabilities, NUM_LEVELS, "level_probabilities")
        )


@dataclass(frozen=True)
class TextChoice:
    """The seeded decision of a sample: the instruction form, and the level when a step text is used."""

    mode: TextMode
    level: int  # 0 .. 3 for level1 .. level4; drawn for every sample, read only when the mode has a step text


def draw_text_choice(rng: np.random.Generator, config: AtomicSamplingConfig) -> TextChoice:
    """Draw the instruction form of one sample.

    Args:
        rng: the sample's Generator; exactly two draws are taken from it (mode, then level), whatever the mode.
        config: AtomicSamplingConfig.

    Returns:
        TextChoice.
    """
    modes = list(TextMode)
    # Both draws always happen, so the later draws of the sample never depend on the mode.
    mode = modes[int(rng.choice(len(modes), p=[config.text_mode_probabilities[m.value] for m in modes]))]
    level = int(rng.choice(NUM_LEVELS, p=config.level_probabilities))
    return TextChoice(mode=mode, level=level)


def format_instruction(mode: TextMode, goal: str, step_text: str) -> str:
    """Build the instruction string of a sample.

    Args:
        mode: TextMode. goal: str main task goal of the episode (e.g. "Cap the pen."). step_text: str text of the
            atomic step at the chosen level (unused for TextMode.GOAL).

    Returns:
        str instruction.
    """
    if mode is TextMode.GOAL_AND_STEP:
        return f"GOAL: {goal} STEP: {step_text}"
    if mode is TextMode.STEP:
        return step_text
    if mode is TextMode.GOAL:
        return goal
    raise ValueError(f"unknown text mode: {mode!r}")


__all__ = [
    "AnchorTable",
    "AtomicSamplingConfig",
    "AtomicSteps",
    "TextChoice",
    "TextMode",
    "build_anchor_table",
    "draw_text_choice",
    "format_instruction",
    "read_atomic_steps",
    "success_run_end_frames",
]
