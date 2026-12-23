"""Tests for openwam/dataloader/utils/lerobotv3.py helpers.

Pure-function tests on in-memory DataFrames / arrays shaped like the LeRobot v3 tables (no parquet IO).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from openwam.dataloader.utils.lerobotv3 import (
    apply_info_splits,
    locate_episode_rows,
    video_frame_offsets,
)

# ---------------------------------------------------------------------------
# apply_info_splits
# ---------------------------------------------------------------------------


@pytest.fixture
def split_eps_df():
    return pd.DataFrame({"episode_index": list(range(20)), "length": [10] * 20})


class TestApplyInfoSplits:
    def test_train_default_fallback_returns_full(self, split_eps_df):
        out = apply_info_splits(split_eps_df, "train", {})
        assert len(out) == 20
        # Index reset
        assert out.index.tolist() == list(range(20))

    def test_val_default_fallback_returns_empty(self, split_eps_df):
        out = apply_info_splits(split_eps_df, "val", {})
        assert len(out) == 0

    def test_info_split_train_range(self, split_eps_df):
        out = apply_info_splits(split_eps_df, "train", {"train": "0:15"})
        assert len(out) == 15
        assert out["episode_index"].max() == 14

    def test_info_split_val_range(self, split_eps_df):
        out = apply_info_splits(split_eps_df, "val", {"train": "0:15", "val": "15:20"})
        assert len(out) == 5
        assert list(out["episode_index"]) == [15, 16, 17, 18, 19]

    def test_malformed_split_spec_raises(self, split_eps_df):
        with pytest.raises(ValueError, match=r"must be 'start:end'"):
            apply_info_splits(split_eps_df, "train", {"train": "not-a-range"})

    def test_split_outside_info_falls_through(self, split_eps_df):
        # Spec only declares "train", val should fall through to default.
        out = apply_info_splits(split_eps_df, "val", {"train": "0:15"})
        assert len(out) == 0


# ---------------------------------------------------------------------------
# video_frame_offsets / locate_episode_rows
# ---------------------------------------------------------------------------

FPS = 20


def _video_eps(starts, lengths):
    """Episodes table of one camera "cam": episode e at frame starts[e] of its mp4, lengths[e] frames."""
    starts, lengths = np.asarray(starts), np.asarray(lengths)
    return pd.DataFrame(
        {
            "episode_index": np.arange(len(starts)),
            "length": lengths,
            "videos/cam/from_timestamp": starts / FPS,
            "videos/cam/to_timestamp": (starts + lengths) / FPS,
        }
    )


class TestVideoFrameOffsets:
    def test_reads_the_recorded_position_past_unlisted_frames(self):
        # The mp4 starts with 300 frames of an unlisted episode and has 40 more between the two listed ones:
        # a sum of listed lengths would give [0, 17].
        eps = _video_eps([300, 357], [17, 25])
        assert video_frame_offsets(eps, "cam", FPS).tolist() == [300, 357]

    def test_float_seconds_round_to_the_frame(self):
        # 931.15 s * 20 = 18623.000000000004 (float noise, still on the grid).
        eps = _video_eps([18623], [508])
        assert video_frame_offsets(eps, "cam", FPS).tolist() == [18623]

    def test_off_grid_timestamp_raises(self):
        eps = _video_eps([10], [5])
        eps["videos/cam/from_timestamp"] = 10.5 / FPS
        with pytest.raises(ValueError, match="episode 0: videos/cam/from_timestamp.*frame grid"):
            video_frame_offsets(eps, "cam", FPS)

    def test_span_must_equal_length(self):
        eps = _video_eps([10], [5])
        eps["length"] = 6
        with pytest.raises(ValueError, match="episode 0: videos/cam spans 5 frames, length is 6"):
            video_frame_offsets(eps, "cam", FPS)


def _shard(blocks):
    """Shard columns (index, episode_index, frame_index) from blocks of (episode, global index of frame 0, length)."""
    index = np.concatenate([np.arange(g, g + n) for _, g, n in blocks])
    episode = np.concatenate([np.full(n, e) for e, _, n in blocks])
    frame = np.concatenate([np.arange(n) for _, _, n in blocks])
    return index, episode, frame


class TestLocateEpisodeRows:
    def test_finds_rows_past_unlisted_rows(self):
        # Unlisted episode 9 (6 rows) first, then listed 3 and 4.
        cols = _shard([(9, 100, 6), (3, 200, 4), (4, 204, 5)])
        out = locate_episode_rows(*cols, np.array([3, 4]), np.array([200, 204]), np.array([4, 5]))
        assert out.tolist() == [6, 10]
        assert out.dtype == np.int64

    def test_missing_frame_zero_raises(self):
        cols = _shard([(3, 200, 4)])
        with pytest.raises(ValueError, match="episode 4: dataset_from_index=300 not in its shard"):
            locate_episode_rows(*cols, np.array([4]), np.array([300]), np.array([4]))

    def test_short_or_mixed_rows_raise(self):
        cols = _shard([(3, 200, 4), (4, 204, 5)])
        with pytest.raises(ValueError, match="episode 3: its 5 shard rows are not contiguous"):
            locate_episode_rows(*cols, np.array([3]), np.array([200]), np.array([5]))
