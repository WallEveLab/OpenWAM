"""Encode a training config's whole prompt set once and write it to ``assets.text_cache_file``.

Run it with the same Hydra overrides as the training launch plus the file path; training then reads the file
(``training.text_cache: true`` + the same ``assets.text_cache_file``) instead of encoding the prompts at startup.
For large prompt sets (atomic step texts, ~10k prompts): each entry is stored packed by the backbone (Wan: only
the prompt's real tokens), and padded back on lookup.

    CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/build_text_cache_file.py <training overrides> \
        assets.text_cache_file=/path/to/text_cache.pt

The file must not exist yet (an existing file is never overwritten).
"""

import logging
import time
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=str(PROJECT_ROOT / "configs"), config_name="train")
def main(cfg: DictConfig) -> None:
    """cfg: the training config (yaml defaults + CLI). Returns: None; writes the file, raises on a bad request."""
    from openwam.config import resolve_config
    from openwam.dataloader.registry import build_dataset
    from openwam.model.common.dtypes import DTYPES
    from openwam.model.video_backbone.common.text_cache import save_text_cache_file
    from openwam.model.video_backbone.registry import LoadMode, build_video_backbone

    resolve_config(cfg)
    path = cfg.assets.text_cache_file
    if path is None:
        raise ValueError("set assets.text_cache_file=<file to write>")
    if not cfg.training.text_cache:
        raise ValueError("training.text_cache is false for this backbone: training would never read the file")
    if Path(path).exists():
        raise FileExistsError(f"{path} exists; delete it or pick another path")

    # The prompts training can draw: the dataset built exactly as the trainer builds it.
    dataset = build_dataset(OmegaConf.merge(cfg.common, cfg.dataloader), split="train")
    prompts = dataset.all_prompts()
    # The video backbone from its upstream weights, in the training compute dtype (the encoder runs as in training).
    backbone = build_video_backbone(cfg.model.video_backbone, LoadMode.PRETRAINED, cfg.assets.video_backbone, None)
    dtype = DTYPES[str(cfg.training.mixed_precision)]
    backbone.set_dtype_device(dtype, torch.device("cuda"))
    backbone.eval()

    start = time.time()
    records = backbone.encode_text_cache_records(prompts)
    meta = {
        "identity": backbone._text_cache_identity(),
        "num_prompts": len(records),
        "batch_size": backbone._text_cache_batch_size,
        "dtype": str(dtype),
    }
    save_text_cache_file(str(path), records, meta)
    size_gb = Path(path).stat().st_size / 1e9
    logger.info("wrote %s: %d prompts, %.2f GB, %.0f s, meta %s", path, len(records), size_gb, time.time() - start, meta)
    print(f"wrote {path}: {len(records)} prompts, {size_gb:.2f} GB")


if __name__ == "__main__":
    main()
