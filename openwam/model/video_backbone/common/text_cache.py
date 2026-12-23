"""Prompt -> text-encoder output cache, built once from a fixed prompt set (training with a frozen text encoder).

A family's ``encode_text`` reads its text through one slot, ``self.text_lookup(prompts)``: by default the online
text encoder, after ``build_text_cache`` a :class:`PromptCache` built from that same encoder, or after
``load_text_cache_file`` a :class:`PackedPromptCache` over a file written once by ``scripts/build_text_cache_file.py``.
All three return the same thing (one entry per prompt), so ``encode_text`` never checks which one it reads.

The file holds each entry *packed* by the family (Wan: only the prompt's real tokens; padding is rebuilt on lookup),
so a large prompt set (atomic step texts: ~10k prompts) costs a few GB on disk instead of 4 MB per prompt on the GPU.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import torch

# Layout version of the text-cache file (bumped when the payload keys change).
TEXT_CACHE_FILE_FORMAT = 1


class PromptCache:
    """Per-prompt encoder outputs, looked up by prompt.

    Args:
        encode: callable list[str] -> list of per-prompt entries (whatever the family's text encoder yields for
            one prompt, e.g. a tuple ``(context (1, L, D), seq_lens (1,))``), in input order.
        prompts: list[str], every prompt the cache must answer. The cache encodes ``dict.fromkeys(prompts + [""])``:
            each prompt once in first-seen order, plus the empty prompt a caption-dropped sample asks for.
        batch_size: int, prompts per ``encode`` call while building.
    """

    def __init__(self, encode: Callable[[list], list], prompts: list, batch_size: int):
        self.entries: dict[str, Any] = {}
        # The one build order of every family (it decides which prompts share an encoder batch).
        prompts = list(dict.fromkeys(list(prompts) + [""]))
        for i in range(0, len(prompts), batch_size):
            chunk = prompts[i : i + batch_size]
            # Each entry stays on the device the encoder produced it on.
            for prompt, entry in zip(chunk, encode(chunk)):
                self.entries[prompt] = entry

    def __call__(self, prompts: list) -> list:
        """Look the prompts up.

        Args:
            prompts: list[str] of B prompts.

        Returns:
            list of the B cached entries, in input order. Raises KeyError on a prompt the cache was not built
            with (the text encoder is parked on CPU, so a miss means the prompt set was incomplete).
        """
        missing = [p for p in prompts if p not in self.entries]
        if missing:
            raise KeyError(f"text cache has no entry for prompts {missing[:3]} (cache size {len(self.entries)})")
        return [self.entries[p] for p in prompts]


class PackedPromptCache:
    """Per-prompt packed records (from a text-cache file), unpacked into encoder entries on lookup.

    Args:
        records: dict prompt -> packed record (CPU tensors, possibly memory-mapped).
        unpack: callable record -> the family's encoder entry on its device (the inverse of its pack).
    """

    def __init__(self, records: Dict[str, Any], unpack: Callable[[Any], Any]):
        self.records = records
        self.unpack = unpack

    def __call__(self, prompts: list) -> list:
        """Args: prompts: list[str] of B prompts. Returns: list of B entries; KeyError on a prompt not in the file."""
        missing = [p for p in prompts if p not in self.records]
        if missing:
            raise KeyError(f"text cache file has no entry for prompts {missing[:3]} (file size {len(self.records)})")
        return [self.unpack(self.records[p]) for p in prompts]


def save_text_cache_file(path: str, records: Dict[str, Any], meta: dict) -> None:
    """Write packed records + provenance to ``path`` atomically (temp file, then rename).

    Args:
        path: str, the file to write (``.pt``).
        records: dict prompt -> packed record (CPU tensors / tuples of them), in encoder-batch order.
        meta: dict of plain values (backbone class, text length, prompt count, encoder batch size, ...).

    Returns:
        None.
    """
    prompts = list(records)
    payload = {"format": TEXT_CACHE_FILE_FORMAT, "meta": meta, "prompts": prompts, "records": [records[p] for p in prompts]}
    tmp = Path(f"{path}.tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_text_cache_file(path: str) -> Tuple[Dict[str, Any], dict]:
    """Read a file written by :func:`save_text_cache_file`, memory-mapped (ranks on one host share the pages).

    Args:
        path: str, the file.

    Returns:
        (records: dict prompt -> packed record in file order, meta: dict). Raises ValueError on another format.
    """
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if payload["format"] != TEXT_CACHE_FILE_FORMAT:
        raise ValueError(f"{path}: text cache format {payload['format']}, this code reads {TEXT_CACHE_FILE_FORMAT}")
    return dict(zip(payload["prompts"], payload["records"])), payload["meta"]


__all__ = ["PackedPromptCache", "PromptCache", "TEXT_CACHE_FILE_FORMAT", "load_text_cache_file", "save_text_cache_file"]
