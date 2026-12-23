"""Which windows a YAM+Sharpa source reader serves: sample index -> (episode, anchor frame, action bound, prompt).

``dataloader.sampling`` picks one of two planners, once, in the reader's constructor; the reader then only calls
``plan(idx, rng)`` / ``len`` / ``all_prompts`` and never branches on the mode:

* :class:`EpisodeWindows` (``episode``): every ``window_stride``-th frame of an episode whose rows t .. t+num_frames-1
  all exist; targets run to the episode end (so a window is always full); prompt = the episode's task.
* :class:`AtomicWindows` (``atomic``): the anchors of ``meta/atomic_steps.parquet`` (frames of success steps,
  :mod:`openwam.dataloader.utils.atomic_labels`); targets stop at the step end + ``transition_frames``; the prompt is
  the goal, the step text or both, drawn from the sample's Generator.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from openwam.dataloader.utils.atomic_labels import (
    AtomicSamplingConfig,
    TextMode,
    build_anchor_table,
    draw_text_choice,
    format_instruction,
    read_atomic_steps,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WindowPlan:
    """One sample's window inside a source reader."""

    ep_local: int  # episode position in the reader (row of its episode table)
    anchor: int  # frame t inside the episode (the current frame; history / targets / future are relative to it)
    action_end: int  # exclusive bound of the real action targets (frame index inside the episode)
    min_action_frames: int  # targets the window always has: fewer real ones repeat the last one; 0 = no minimum
    prompt: str  # the sample's instruction


class EpisodeWindows:
    """Whole-episode windows: the reader's stride-spaced window index (the behavior before atomic sampling)."""

    def __init__(
        self,
        cum_n_starts: np.ndarray,
        window_stride: int,
        episode_lengths: np.ndarray,
        episode_prompts: Sequence[str],
        prompts: Sequence[str],
    ):
        """
        Args:
            cum_n_starts: (E + 1,) int64 cumulative window counts per episode (the reader's window index).
            window_stride: int >= 1, frames between consecutive window starts of one episode.
            episode_lengths: (E,) int64 frames per episode.
            episode_prompts: E str, the task prompt of each episode.
            prompts: sorted list[str], every prompt the source can carry (the text-cache list).
        """
        self._cum_n_starts = cum_n_starts
        self._window_stride = int(window_stride)
        self._episode_lengths = episode_lengths
        self._episode_prompts = list(episode_prompts)
        self._prompts = list(prompts)

    def __len__(self) -> int:
        return int(self._cum_n_starts[-1])

    def plan(self, idx: int, rng: np.random.Generator) -> WindowPlan:
        """idx: int in [0, len); rng: the sample's Generator (no draw). Returns: WindowPlan, targets to the episode end."""
        ep = int(np.searchsorted(self._cum_n_starts, idx, side="right") - 1)
        offset = (idx - int(self._cum_n_starts[ep])) * self._window_stride
        return WindowPlan(ep, offset, int(self._episode_lengths[ep]), 0, self._episode_prompts[ep])

    def all_prompts(self) -> List[str]:
        """Returns: sorted list[str], every prompt :meth:`plan` can return (a superset: all tasks of the source)."""
        return list(self._prompts)


class AtomicWindows:
    """Windows anchored on the success steps of ``meta/atomic_steps.parquet`` (train split only)."""

    def __init__(
        self,
        dataset_dir: str,
        fps: float,
        episode_indices: np.ndarray,
        episode_lengths: np.ndarray,
        episode_prompts: Sequence[str],
        config: AtomicSamplingConfig,
        dataset_id: str,
    ):
        """Read the labels of one source and build its anchor table.

        Args:
            dataset_dir: str, LeRobot root holding ``meta/atomic_steps.parquet``.
            fps: float, the source's frame rate (timestamps -> frames).
            episode_indices: (E,) int64 ``episode_index`` of each episode of the reader, in reader order.
            episode_lengths: (E,) int64 frames per episode.
            episode_prompts: E str, the main task goal of each episode (its single task prompt).
            config: AtomicSamplingConfig.
            dataset_id: str, source name for logs and errors.
        """
        self._config = config
        self._episode_prompts = list(episode_prompts)
        lengths = {int(e): int(n) for e, n in zip(episode_indices, episode_lengths)}
        steps = read_atomic_steps(dataset_dir, fps, lengths)
        unlabeled = sorted(set(lengths) - set(steps.episode_index.tolist()))
        if unlabeled and config.require_all_episodes_labeled:
            raise ValueError(
                f"{dataset_dir}: {len(unlabeled)} of {len(lengths)} episodes have no atomic labels "
                f"(first: {unlabeled[:10]}) and atomic_sampling.require_all_episodes_labeled is true"
            )
        table = build_anchor_table(steps, config.min_remaining_frames, config.transition_frames)
        # episode_index -> reader position, applied to every anchor once.
        position = {int(e): i for i, e in enumerate(episode_indices)}
        self._anchor_ep_local = np.asarray([position[int(e)] for e in table.episode_index], dtype=np.int64)
        self._steps, self._table = steps, table
        logger.info(
            "AtomicWindows(%s): %d labeled / %d unlabeled episodes, %d steps (%d success), %d anchors",
            dataset_id,
            len(lengths) - len(unlabeled),
            len(unlabeled),
            len(steps.episode_index),
            int(steps.is_success.sum()),
            len(table.frame),
        )

    def __len__(self) -> int:
        return int(len(self._table.frame))

    def plan(self, idx: int, rng: np.random.Generator) -> WindowPlan:
        """Map anchor ``idx`` to its window and draw its instruction.

        Args:
            idx: int in [0, len), a row of the anchor table.
            rng: the sample's Generator; two draws (text mode, level), see ``draw_text_choice``.

        Returns:
            WindowPlan: the anchor frame and action bound of the table (one bound for every text form), the drawn
            instruction, and ``min_step_actions`` targets when the instruction names the step (0 for goal-only:
            the goal is not finished at the step end, so it is never taught to stop there).
        """
        choice = draw_text_choice(rng, self._config)
        ep = int(self._anchor_ep_local[idx])
        step_text = self._steps.level_texts[int(self._table.step_row[idx])][choice.level]
        min_frames = 0 if choice.mode is TextMode.GOAL else self._config.min_step_actions
        return WindowPlan(
            ep_local=ep,
            anchor=int(self._table.frame[idx]),
            action_end=int(self._table.action_end_frame[idx]),
            min_action_frames=min_frames,
            prompt=format_instruction(choice.mode, self._episode_prompts[ep], step_text),
        )

    def all_prompts(self) -> List[str]:
        """Exactly the prompts :meth:`plan` can return: each form / level of positive probability, anchored steps only.

        Returns:
            sorted list[str].
        """
        modes = self._config.text_mode_probabilities
        levels = [i for i, p in enumerate(self._config.level_probabilities) if p > 0]
        prompts = set()
        # One entry per step that holds an anchor (its episode gives the goal).
        anchored_rows, first = np.unique(self._table.step_row, return_index=True)
        for row, a in zip(anchored_rows.tolist(), first.tolist()):
            goal = self._episode_prompts[int(self._anchor_ep_local[a])]
            for mode in TextMode:
                if modes[mode.value] > 0:
                    prompts.update(format_instruction(mode, goal, self._steps.level_texts[row][lv]) for lv in levels)
        return sorted(prompts)


__all__ = ["AtomicWindows", "EpisodeWindows", "WindowPlan"]
