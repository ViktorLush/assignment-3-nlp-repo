"""Frozen Qwen3-Embedding-0.6B matrices.

The measured run uses the matrices stored in cache/. Those files travel with
the repository. If they are missing, this module downloads the same checkpoint
and encodes the texts: last non-padding token, L2 norm, no instruction, maximum
length 128, float32.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
MAX_LENGTH = 128
BATCH_SIZE = 8


def _validate(values, rows, path):
    if values.shape != (rows, 1024) or values.dtype != np.float32:
        raise ValueError(f"{path} must contain float32 embeddings of shape ({rows}, 1024)")
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite embeddings in {path}")
    norms = np.linalg.norm(values, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError(f"Embeddings in {path} must be unit normalized")


def _load_matrix(path, rows):
    stored = np.load(path)
    ids = stored["row_ids"].astype(int)
    embeddings = stored["embeddings"]
    if set(ids.tolist()) != set(range(rows)):
        raise ValueError(f"{path} does not contain every row id")
    ordered = np.empty_like(embeddings)
    ordered[ids] = embeddings
    _validate(ordered, rows, path)
    return ordered


def _ensure_encoder_packages():
    try:
        import torch
        import transformers
    except ImportError:
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "torch",
                "transformers",
            ]
        )
        import torch
        import transformers
    return torch, transformers


def _device(torch):
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _last_token(hidden, mask):
    import torch

    if bool((mask[:, -1].sum() == mask.shape[0]).item()):
        return hidden[:, -1]
    positions = mask.shape[1] - 1 - torch.flip(mask, [1]).argmax(1)
    return hidden[torch.arange(len(hidden), device=hidden.device), positions]


def encode_texts(texts):
    """Download the pinned checkpoint and encode one list of texts."""
    torch, transformers = _ensure_encoder_packages()
    torch.manual_seed(42)
    device = _device(torch)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        MODEL_ID, revision=REVISION, padding_side="left", trust_remote_code=False
    )
    model = transformers.AutoModel.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        dtype=torch.float32,
        trust_remote_code=False,
        attn_implementation="sdpa",
    ).to(device).eval()
    model.requires_grad_(False)
    lengths = [len(tokens) for tokens in tokenizer(list(texts), truncation=False)["input_ids"]]
    if max(lengths) > MAX_LENGTH:
        raise ValueError("A text exceeds 128 tokens; the frozen encoder does not truncate")
    chunks = []
    with torch.inference_mode():
        for offset in range(0, len(texts), BATCH_SIZE):
            batch = tokenizer(
                list(texts[offset : offset + BATCH_SIZE]),
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to(device)
            hidden = model(**batch).last_hidden_state
            pooled = _last_token(hidden, batch["attention_mask"])
            chunks.append(torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy())
    embeddings = np.concatenate(chunks).astype(np.float32)
    _validate(embeddings, len(texts), MODEL_ID)
    del model
    return embeddings


def _save_matrix(path, embeddings):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        row_ids=np.arange(len(embeddings), dtype=np.int64),
        embeddings=embeddings,
    )


def prepare_embeddings(root, texts, test_texts):
    """Return train and test matrices, loading the stored cache or encoding."""
    root = Path(root)
    train_path = root / "cache" / "train_embeddings.npz"
    test_path = root / "cache" / "test_embeddings.npz"
    if train_path.is_file() and test_path.is_file():
        train = _load_matrix(train_path, len(texts))
        test = _load_matrix(test_path, len(test_texts))
        return train, test, "stored Qwen3-Embedding-0.6B cache"
    print(
        f"Embedding cache is missing. Downloading {MODEL_ID} @ {REVISION} and encoding.",
        flush=True,
    )
    train = encode_texts(texts)
    test = encode_texts(test_texts)
    _save_matrix(train_path, train)
    _save_matrix(test_path, test)
    return train, test, "encoded from downloaded Qwen3-Embedding-0.6B weights"
