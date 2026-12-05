"""Study-specific access rules around the shared frozen inference helpers."""

import os

from .embeddings import download_checkpoint, encode_qwen
from .embeddings import last_token_pool as last_token_pool
from .runtime import device as device
from .runtime import release as release


def checkpoint_cache(study):
    return os.environ.get(
        "PHASE3_CHECKPOINT_CACHE", str(study.output / "cache/checkpoints")
    )


def snapshot(study, key):
    return download_checkpoint(study.manifest["models"][key], checkpoint_cache(study))


def embed(study, texts, row_ids, tag):
    if tag != "fit799" and not (study.output / "model_selection.json").exists():
        raise ValueError("Freeze final selection before holdout/test inference")
    return encode_qwen(
        texts,
        row_ids,
        checkpoint=study.manifest["models"]["qwen"],
        spec=study.manifest["EXP-08"],
        cache_dir=study.output / "cache/embeddings",
        checkpoint_cache=checkpoint_cache(study),
        tag=tag,
    )
