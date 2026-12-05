"""Frozen Qwen inference and fingerprinted caches, shared by studies and export."""

import logging
import time
from pathlib import Path

import numpy as np

from .data import sha256
from .runtime import device, release
from .utils import fingerprint, read_json, write_json

LOGGER = logging.getLogger(__name__)
CHECKPOINT_FILES = [
    "config.json",
    "model.safetensors",
    "pytorch_model.bin",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "spm.model",
]


def download_checkpoint(checkpoint, cache_dir):
    from huggingface_hub import snapshot_download

    return snapshot_download(
        checkpoint["model_id"],
        revision=checkpoint["revision"],
        token=False,
        cache_dir=str(cache_dir),
        allow_patterns=CHECKPOINT_FILES,
    )


def last_token_pool(hidden, mask):
    """Official last-nonpadding-token pooling for either padding side."""
    import torch

    if bool((mask[:, -1].sum() == mask.shape[0]).item()):
        return hidden[:, -1]
    positions = mask.shape[1] - 1 - torch.flip(mask, [1]).argmax(1)
    return hidden[torch.arange(len(hidden), device=hidden.device), positions]


def validate_embeddings(values, rows):
    if (
        values.shape != (rows, 1024)
        or values.dtype != np.float32
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid Qwen embeddings")
    if not np.allclose(np.linalg.norm(values, axis=1), 1.0, atol=1e-5):
        raise ValueError("Qwen embeddings must be unit normalized")


def encode_qwen(texts, row_ids, *, checkpoint, spec, cache_dir, checkpoint_cache, tag):
    """Apply the frozen checkpoint; no labels or fitted preprocessing statistics."""
    texts, row_ids = list(texts), np.asarray(row_ids, dtype=int)
    if not texts or len(texts) != len(row_ids):
        raise ValueError("Embedding inputs and row IDs must align")
    dev = device()
    key = fingerprint(
        {
            "texts": texts,
            "row_ids": row_ids.tolist(),
            "spec": spec,
            "checkpoint": checkpoint,
            "device": dev,
        }
    )
    path = Path(cache_dir) / f"{tag}-{key[:16]}.npz"
    if path.exists():
        meta = read_json(path.with_suffix(".json"))
        if meta["fingerprint"] != key or meta["sha256"] != sha256(path):
            raise ValueError("Embedding cache changed")
        with np.load(path) as stored:
            if not np.array_equal(stored["row_ids"], row_ids):
                raise ValueError("Embedding cache row mismatch")
            embeddings = stored["embeddings"].copy()
        validate_embeddings(embeddings, len(texts))
        return embeddings

    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(42)
    torch.set_num_threads(4)
    started = time.perf_counter()
    local = download_checkpoint(checkpoint, checkpoint_cache)
    tokenizer = AutoTokenizer.from_pretrained(
        local, padding_side="left", trust_remote_code=False, local_files_only=True
    )
    model = (
        AutoModel.from_pretrained(
            local,
            dtype=torch.float32,
            trust_remote_code=False,
            local_files_only=True,
            attn_implementation="sdpa",
        )
        .to(dev)
        .eval()
    )
    model.requires_grad_(False)
    load_seconds = time.perf_counter() - started
    try:
        lengths = [
            len(tokens) for tokens in tokenizer(texts, truncation=False)["input_ids"]
        ]
        if max(lengths) > spec["max_length"]:
            raise ValueError(
                "Registered max_length would truncate input; stop rather than change the frozen method"
            )
        chunks = []
        started = time.perf_counter()
        with torch.inference_mode():
            for offset in range(0, len(texts), spec["batch_size"]):
                batch = tokenizer(
                    texts[offset : offset + spec["batch_size"]],
                    padding=True,
                    truncation=True,
                    max_length=spec["max_length"],
                    return_tensors="pt",
                ).to(dev)
                hidden = model(**batch).last_hidden_state
                pooled = last_token_pool(hidden, batch["attention_mask"])
                chunks.append(
                    torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy()
                )
                LOGGER.debug(
                    "Qwen %s: %d/%d",
                    tag,
                    min(offset + spec["batch_size"], len(texts)),
                    len(texts),
                )
        embeddings = np.concatenate(chunks).astype(np.float32)
        validate_embeddings(embeddings, len(texts))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, row_ids=row_ids, embeddings=embeddings)
        write_json(
            path.with_suffix(".json"),
            {
                "fingerprint": key,
                "sha256": sha256(path),
                "checkpoint": checkpoint,
                "spec": spec,
                "device": dev,
                "encoding_seconds": time.perf_counter() - started,
                "load_seconds": load_seconds,
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": 0,
                "max_tokens": max(lengths),
                "p50_tokens": float(np.median(lengths)),
                "truncated_rows": 0,
                "embedding_bytes": embeddings.nbytes,
                "driver_allocated_bytes_after_encoding": torch.mps.driver_allocated_memory()
                if dev == "mps"
                else None,
            },
        )
        return embeddings
    finally:
        del model
        release()
