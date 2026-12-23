"""Text-cache file: save / mmap-load round trip, packed lookup, Wan's pack (real tokens only) and unpack (re-pad)."""

from types import SimpleNamespace

import pytest
import torch

from openwam.model.video_backbone.common.text_cache import (
    PackedPromptCache,
    PromptCache,
    load_text_cache_file,
    save_text_cache_file,
)
from openwam.model.video_backbone.wan.backbone import WanBackbone

L, D = 16, 8  # padded text length / context width of these tests


def _wan_like_encode(prompts: list) -> list:
    """Stand-in for Wan's online encoder: (context (1, L, D) zero past the prompt, seq_lens (1,)); n = len(words) + 1."""
    out = []
    for p in prompts:
        n = len(p.split()) + 1
        ctx = torch.zeros(1, L, D, dtype=torch.bfloat16)
        ctx[:, :n] = torch.randn(1, n, D, generator=torch.Generator().manual_seed(len(p))).to(torch.bfloat16)
        out.append((ctx, torch.tensor([n])))
    return out


def _wan_stub():
    """Returns: an object with what Wan's pack / unpack read (text_max_length, device)."""
    return SimpleNamespace(text_max_length=L, device=torch.device("cpu"))


def test_wan_pack_keeps_only_real_tokens_and_unpack_restores_the_entry():
    stub = _wan_stub()
    for ctx, n in _wan_like_encode(["pick up the pen", "", "a b c d e f g"]):
        tokens, seq = WanBackbone._pack_text_entry(stub, (ctx, n))
        assert tokens.shape == (1, int(n), D)
        ctx2, n2 = WanBackbone._unpack_text_entry(stub, (tokens, seq))
        assert torch.equal(ctx2, ctx) and torch.equal(n2, n) and ctx2.dtype == ctx.dtype


def test_file_round_trip_equals_the_in_process_cache(tmp_path):
    stub = _wan_stub()
    prompts = ["Cap the pen.", "GOAL: Cap the pen. STEP: Grasp the pen.", "Grasp the pen."]
    in_process = PromptCache(_wan_like_encode, prompts, batch_size=2)
    records = {p: WanBackbone._pack_text_entry(stub, e) for p, e in in_process.entries.items()}
    path = tmp_path / "cache.pt"
    save_text_cache_file(str(path), records, {"identity": {"backbone": "WanBackbone"}})
    loaded, meta = load_text_cache_file(str(path))
    assert meta == {"identity": {"backbone": "WanBackbone"}}
    # File order = encoder-batch order, "" included (caption dropout).
    assert list(loaded) == prompts + [""]
    cache = PackedPromptCache(loaded, lambda r: WanBackbone._unpack_text_entry(stub, r))
    for p, (ctx, n) in zip(prompts + [""], cache(prompts + [""])):
        want_ctx, want_n = in_process.entries[p]
        assert torch.equal(ctx, want_ctx) and torch.equal(n, want_n)


def test_packed_lookup_raises_on_an_unknown_prompt(tmp_path):
    cache = PackedPromptCache({"a": torch.zeros(1)}, lambda r: r)
    with pytest.raises(KeyError, match="no entry"):
        cache(["a", "b"])


def test_save_never_leaves_a_partial_file(tmp_path):
    path = tmp_path / "cache.pt"
    save_text_cache_file(str(path), {"a": torch.zeros(2)}, {})
    assert path.exists() and not (tmp_path / "cache.pt.tmp").exists()


def test_packed_slices_of_a_batch_are_saved_compact(tmp_path):
    # An entry is a view of its (B, L, D) batch; the file must hold only the real tokens.
    stub = _wan_stub()
    batch = torch.zeros(64, 4096, D, dtype=torch.bfloat16)
    stub.text_max_length = 4096
    record = WanBackbone._pack_text_entry(stub, (batch[:1], torch.tensor([3])))
    path = tmp_path / "cache.pt"
    save_text_cache_file(str(path), {"p": record}, {})
    assert path.stat().st_size < 64 * 1024  # a full batch storage would be 4 MB
