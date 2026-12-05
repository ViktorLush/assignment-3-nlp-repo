"""One permitted frozen encoder; local CPU inference, fingerprinted caches."""

import hashlib
import json
import os
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .data import sha256
from .utils import write_json

_LOADED = {}


def encoder_spec(output):
    manifest = json.loads((output / "experiment_manifest.json").read_text())
    gate = json.loads((output / "sources/permission_gate.json").read_text())
    spec = manifest["encoder"]
    if (
        gate["status"] != "permitted"
        or gate["revision"] != spec["revision"]
        or gate["license"] != "apache-2.0"
    ):
        raise ValueError("Pinned encoder permission/license gate failed")
    if not (output / "stages/EXP-04.json").is_file():
        raise ValueError("Freeze the lexical baseline before loading an encoder")
    return spec


def load_encoder(output):
    spec = encoder_spec(output)
    key = (str(output.resolve()), spec["revision"])
    if key in _LOADED:
        return _LOADED[key]
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(spec["seed"])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    checkpoint_dir = Path(
        os.environ.get("PHASE2_CHECKPOINT_CACHE", str(output / "cache/checkpoint"))
    )
    start = time.perf_counter()
    # Download weights and tokenizer/configuration only, never repository Python
    # code, training scripts or the encoder's original training corpora.
    snapshot = snapshot_download(
        spec["model_id"],
        revision=spec["revision"],
        token=False,
        cache_dir=str(checkpoint_dir),
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.txt",
        ],
    )
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    model = AutoModel.from_pretrained(
        snapshot,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.float32,
    )
    model.to("cpu").eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if any(p.requires_grad for p in model.parameters()) or model.training:
        raise RuntimeError("Encoder must be frozen with dropout disabled")
    metadata = {
        "spec": spec,
        "versions": {
            name: version(name)
            for name in ("torch", "transformers", "huggingface-hub", "safetensors")
        },
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "trainable_parameter_count": 0,
        "load_download_seconds": time.perf_counter() - start,
        "downloaded_files": {
            p.name: sha256(p) for p in Path(snapshot).iterdir() if p.is_file()
        },
        "tokenizer_class": type(tokenizer).__name__,
        "model_class": type(model).__name__,
        "original_text_policy": "No extra preprocessing or prefixes; checkpoint tokenizer handles its own casing",
    }
    # Keep every real load's timing rather than overwriting prior measurements.
    log_path = output / "encoder_loads.json"
    loads = json.loads(log_path.read_text()) if log_path.exists() else []
    loads.append(metadata)
    write_json(log_path, loads)
    _LOADED[key] = (tokenizer, model, spec)
    return _LOADED[key]


def embed_texts(output, texts, row_ids, tag):
    """Frozen transformation only: no labels, fitting, calibration or test statistics."""
    if tag != "fit799" and not (output / "model_selection.json").exists():
        raise ValueError(
            "Freeze final selection before encoding holdout or test inputs"
        )
    texts, row_ids = list(texts), np.asarray(row_ids, dtype=int)
    if len(texts) != len(row_ids):
        raise ValueError("Text/ID alignment mismatch")
    spec = encoder_spec(output)
    fingerprint = hashlib.sha256(
        json.dumps(
            {"texts": texts, "row_ids": row_ids.tolist(), "spec": spec},
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    directory = output / "cache/embeddings"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{tag}-{fingerprint[:16]}.npz"
    metadata_path = path.with_suffix(".json")
    if path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata["fingerprint"] != fingerprint or metadata["npz_sha256"] != sha256(
            path
        ):
            raise ValueError("Embedding cache fingerprint mismatch")
        with np.load(path) as z:
            if not np.array_equal(z["row_ids"], row_ids):
                raise ValueError("Embedding cache row mismatch")
            embeddings = z["embeddings"].copy()
        validate_embeddings(embeddings, len(texts), spec["dimensions"])
        return embeddings
    tokenizer, model, spec = load_encoder(output)
    import torch

    chunks = []
    lengths = []
    start = time.perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(texts), spec["batch_size"]):
            batch = texts[offset : offset + spec["batch_size"]]
            lengths.extend(
                len(ids) for ids in tokenizer(batch, truncation=False)["input_ids"]
            )
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=spec["max_length"],
                return_tensors="pt",
            )
            hidden = model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            chunks.append(
                torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy()
            )
    embeddings = np.concatenate(chunks).astype(np.float32)
    validate_embeddings(embeddings, len(texts), spec["dimensions"])
    np.savez_compressed(path, row_ids=row_ids, embeddings=embeddings)
    write_json(
        metadata_path,
        {
            "fingerprint": fingerprint,
            "tag": tag,
            "rows": len(texts),
            "spec": spec,
            "dimensions": spec["dimensions"],
            "dtype": str(embeddings.dtype),
            "npz_sha256": sha256(path),
            "encoding_seconds": time.perf_counter() - start,
            "embedding_bytes": embeddings.nbytes,
            "max_observed_wordpieces_including_special_tokens": max(lengths),
            "texts_truncated": sum(length > spec["max_length"] for length in lengths),
        },
    )
    print(
        f"Encoded {len(texts)} {tag} texts into {embeddings.shape[1]} frozen dimensions",
        flush=True,
    )
    return embeddings


def validate_embeddings(embeddings, rows, dimensions):
    if (
        embeddings.shape != (rows, dimensions)
        or embeddings.dtype != np.float32
        or not np.isfinite(embeddings).all()
    ):
        raise ValueError("Invalid embedding array")
    if not np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5):
        raise ValueError("Expected unit-normalized embeddings")
