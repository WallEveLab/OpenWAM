"""Shared helpers for the LeRobot v3 single-bucket reader (``LeRobotV3Reader``).

The reader's setup recipe: read ``meta/info.json``, concatenate the per-shard ``meta/episodes/*.parquet``, sort by
``episode_index``, trim by an info-declared train/val split, then place each episode in its mp4s (recorded
``from_timestamp``) and data shard (recorded ``dataset_from_index``). These helpers are stateless module-level
functions: they take what they need as arguments and return plain values.

Functions
---------
- parse_info_json(dataset_dir)
    Read ``<dataset_dir>/meta/info.json`` and return the dict along with a couple of normalised defaults
    (``data_path`` and ``video_path`` templates filled in when missing).

- load_episodes_parquet(dataset_dir)
    Concatenate every ``meta/episodes/*.parquet`` shard into a single sorted pandas DataFrame, dropping any
    ``stats/*`` columns.

- video_frame_offsets(eps, camera, fps)
    Each episode's first frame inside its mp4: ``from_timestamp * fps`` (checked on the frame grid and against
    ``length``). Never a sum of listed lengths: an mp4 may hold frames of episodes the table does not list.

- locate_episode_rows(shard_index, shard_episode, shard_frame, episode_index, from_index, length)
    Each episode's first row inside its data shard, found by ``dataset_from_index`` in the shard's ``index``
    column; checks the episode's rows are contiguous and complete.

- apply_info_splits(eps_df, split, info_splits, *, source_name=...)
    Honor ``info.json["splits"][split]`` when present; otherwise default train to the full eps_df and val to empty.
    Raises with a clear message on malformed split specs.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)


_DEFAULT_DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
_DEFAULT_VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"


def parse_info_json(dataset_dir: Path) -> dict:
    """Read ``<dataset_dir>/meta/info.json`` and fill in default templates.

    Returns the raw dict augmented with default ``data_path`` /
    ``video_path`` entries when the file omits them.
    """
    info_path = dataset_dir / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info.setdefault("data_path", _DEFAULT_DATA_PATH)
    info.setdefault("video_path", _DEFAULT_VIDEO_PATH)
    return info


def load_episodes_parquet(dataset_dir: Path) -> pd.DataFrame:
    """Concatenate per-shard episodes parquet into one sorted DataFrame.

    Drops any ``stats/*`` column at read time (they aren't consumed by the
    readers and skipping them halves the read cost on shards that ship
    pre-computed stats columns).

    Raises FileNotFoundError when no shard exists.
    """
    eps_paths = sorted((dataset_dir / "meta" / "episodes").rglob("*.parquet"))
    if not eps_paths:
        raise FileNotFoundError(f"No episode parquet under {dataset_dir}/meta/episodes")
    schema_cols = pq.read_schema(eps_paths[0]).names
    keep_cols = [c for c in schema_cols if not c.startswith("stats/")]
    eps_tables = [pq.read_table(p, columns=keep_cols) for p in eps_paths]
    eps = pa.concat_tables(eps_tables).to_pandas()
    return eps.sort_values("episode_index").reset_index(drop=True)


# A recorded timestamp must sit within this many frames of the fps frame grid.
FRAME_GRID_TOLERANCE = 1e-3


def video_frame_offsets(eps: pd.DataFrame, camera: str, fps: float) -> np.ndarray:
    """First frame of every episode inside its mp4, from the recorded ``from_timestamp`` (as LeRobot v3 decodes).

    An mp4 may hold frames of episodes that ``meta/episodes`` does not list (a dataset filtered from a larger one
    without re-cutting its videos), so the position is read, never summed from the listed lengths.

    Args:
        eps: DataFrame of N episodes with ``length`` and ``videos/<camera>/{from,to}_timestamp`` (seconds in the mp4).
        camera: str, video feature key.
        fps: float, frames per second of the dataset (info.json).

    Returns:
        (N,) int64 frame index of each episode's frame 0 in its mp4. Raises when a timestamp is off the frame grid
        or the recorded span is not ``length`` frames.
    """
    span = {}
    for side in ("from", "to"):
        position = eps[f"videos/{camera}/{side}_timestamp"].to_numpy(dtype=np.float64) * fps
        frame = np.round(position)
        off_grid = np.flatnonzero(~np.isfinite(position) | (np.abs(position - frame) > FRAME_GRID_TOLERANCE))
        if len(off_grid):
            e = off_grid[0]
            raise ValueError(
                f"episode {int(eps['episode_index'].iloc[e])}: videos/{camera}/{side}_timestamp="
                f"{position[e] / fps} is not on the {fps} fps frame grid"
            )
        span[side] = frame.astype(np.int64)
    # The recorded span must hold exactly the episode's rows.
    length = eps["length"].to_numpy(dtype=np.int64)
    bad = np.flatnonzero(span["to"] - span["from"] != length)
    if len(bad):
        e = bad[0]
        raise ValueError(
            f"episode {int(eps['episode_index'].iloc[e])}: videos/{camera} spans {span['to'][e] - span['from'][e]} "
            f"frames, length is {length[e]}"
        )
    return span["from"]


def locate_episode_rows(
    shard_index: np.ndarray,
    shard_episode: np.ndarray,
    shard_frame: np.ndarray,
    episode_index: np.ndarray,
    from_index: np.ndarray,
    length: np.ndarray,
) -> np.ndarray:
    """Row of every episode's frame 0 inside one data shard, found by its recorded global ``index``.

    The shard may hold rows of episodes that are not listed; every listed episode's rows must be contiguous and
    complete (the same check egosteer's reader makes).

    Args:
        shard_index: (R,) int64, the shard's ``index`` column (global frame index).
        shard_episode: (R,) int64, the shard's ``episode_index`` column.
        shard_frame: (R,) int64, the shard's ``frame_index`` column.
        episode_index: (N,) int64, the episodes stored in this shard.
        from_index: (N,) int64, their ``dataset_from_index`` (global index of frame 0).
        length: (N,) int64, their row counts.

    Returns:
        (N,) int64 shard row of each episode's frame 0. Raises when an episode's frame 0 is missing or its next
        ``length`` rows are not that episode's frames 0..length-1 with consecutive global indices.
    """
    order = np.argsort(shard_index, kind="stable")
    pos = np.searchsorted(shard_index[order], from_index)
    found = (pos < len(order)) & (shard_index[order[np.minimum(pos, len(order) - 1)]] == from_index)
    if not found.all():
        e = np.flatnonzero(~found)[0]
        raise ValueError(f"episode {int(episode_index[e])}: dataset_from_index={int(from_index[e])} not in its shard")
    start = order[pos]
    for e in range(len(start)):
        rows = slice(int(start[e]), int(start[e] + length[e]))
        frames = np.arange(length[e])
        ok = len(shard_index[rows]) == length[e]
        ok = ok and (shard_episode[rows] == episode_index[e]).all() and (shard_frame[rows] == frames).all()
        ok = ok and (shard_index[rows] == from_index[e] + frames).all()
        if not ok:
            raise ValueError(f"episode {int(episode_index[e])}: its {int(length[e])} shard rows are not contiguous")
    return start.astype(np.int64)


def apply_info_splits(
    eps_df: pd.DataFrame,
    split: str,
    info_splits: dict,
    *,
    source_name: str = "dataset",
) -> pd.DataFrame:
    """Honor ``info.json[splits][split]`` when declared; default otherwise.

    - If ``split`` appears in ``info_splits``: expect ``"start:end"`` (int
      bounds, half-open), filter ``eps_df`` to ``episode_index ∈ [start, end)``.
    - Otherwise: ``train`` returns the full eps_df, anything else returns
      empty. Pretraining-only projects depend on the empty-val path; if
      future consumers need a different fallback they can add it here.

    Raises ValueError on a malformed split spec.
    """
    if split in info_splits:
        spec = info_splits[split]
        try:
            start_str, end_str = spec.split(":")
            start, end = int(start_str), int(end_str)
        except (ValueError, AttributeError):
            raise ValueError(f"info.json splits.{split} must be 'start:end', got {spec!r}")
        sel = eps_df[(eps_df["episode_index"] >= start) & (eps_df["episode_index"] < end)].reset_index(drop=True)
        logger.info(
            "%s: split=%s from info.json (episode_index %d:%d, %d eps)",
            source_name,
            split,
            start,
            end,
            len(sel),
        )
        return sel
    return eps_df.reset_index(drop=True) if split == "train" else eps_df.iloc[0:0].reset_index(drop=True)


__all__ = [
    "parse_info_json",
    "load_episodes_parquet",
    "video_frame_offsets",
    "locate_episode_rows",
    "apply_info_splits",
]
