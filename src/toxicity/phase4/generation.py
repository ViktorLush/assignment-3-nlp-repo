"""Batched local Hugging Face generation and validated, resumable JSON records."""

import json
import time
from pathlib import Path

from ..runtime import release
from ..utils import fingerprint, read_json, utc_now, write_json
from .prompts import parse_output


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_json(temporary, value)
    temporary.replace(path)


class HuggingFaceGenerator:
    """One model on one CUDA GPU; no APIs, training, or automatic checkpoint search."""

    def __init__(self, config, cache_dir):
        self.config, self.cache_dir = config, str(cache_dir)
        self.model = self.tokenizer = None
        self.last_stats = {}

    def _load(self):
        if self.model is not None:
            return
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("Real Phase 4 generation requires a Kaggle CUDA GPU")
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        checkpoint = self.config["generator"]
        local = snapshot_download(
            checkpoint["model_id"],
            revision=checkpoint["revision"],
            token=False,
            cache_dir=self.cache_dir,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "LICENSE*"],
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            local, padding_side="left", trust_remote_code=False, local_files_only=True
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                local,
                torch_dtype=torch.float16,
                attn_implementation="sdpa",
                trust_remote_code=False,
                local_files_only=True,
            )
            .to("cuda")
            .eval()
        )
        self.model.requires_grad_(False)
        torch.cuda.reset_peak_memory_stats()

    def __call__(self, messages):
        import torch

        self._load()
        prompts = [
            self.tokenizer.apply_chat_template(
                item, tokenize=False, add_generation_prompt=True
            )
            for item in messages
        ]
        encoded = self.tokenizer(
            prompts, padding=True, truncation=False, return_tensors="pt"
        )
        if encoded["input_ids"].shape[1] > self.config["max_input_tokens"]:
            raise ValueError(
                "Prompt exceeds registered context budget; no silent truncation"
            )
        encoded = encoded.to("cuda")
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(
                **encoded,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                max_new_tokens=self.config["max_new_tokens"],
                pad_token_id=self.tokenizer.pad_token_id,
            )
        torch.cuda.synchronize()
        generated = output[:, encoded["input_ids"].shape[1] :]
        self.last_stats = {
            "batch_rows": len(messages),
            "padded_input_tokens": encoded["input_ids"].numel(),
            "generated_tokens_including_batch_padding": generated.numel(),
            "seconds": time.perf_counter() - started,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)

    def close(self):
        self.model = self.tokenizer = None
        release()


class JsonEngine:
    """Cache keys include the full request, decoding, checkpoint and fitting context.

    Invalid results are retried once with a format-only repair, then fail closed.
    Failed cache entries remain failed on resume; a new study is required to change policy.
    """

    def __init__(self, generate, config, cache_dir, *, batch_size=2, resume=True):
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        self.generate, self.config = generate, config
        self.cache_dir, self.batch_size, self.resume = (
            Path(cache_dir),
            batch_size,
            resume,
        )
        self.cache_hits = 0

    def run(self, requests, kind, context):
        records, pending = {}, []
        for request in requests:
            key = fingerprint(
                dict(request=request, kind=kind, context=context, config=self.config)
            )
            path = self.cache_dir / f"{key}.json"
            if path.exists():
                if not self.resume:
                    raise ValueError(
                        "Cache exists but resume is disabled; choose a fresh output directory"
                    )
                stored = read_json(path)
                digest = stored.pop("record_sha256", None)
                if stored.get("key") != key or fingerprint(stored) != digest:
                    raise ValueError("Generation cache integrity mismatch")
                stored["record_sha256"] = digest
                if stored["status"] != "completed":
                    raise ValueError(
                        f"Previously failed generation for row {request['row_id']}; see {path}"
                    )
                if (
                    parse_output(stored["attempts"][-1]["raw"], kind)
                    != stored["parsed"]
                ):
                    raise ValueError("Cached output differs from parsed generation")
                records[request["row_id"]] = stored
                self.cache_hits += 1
            else:
                pending.append((request, key, path))
        if len({r["row_id"] for r in requests}) != len(requests):
            raise ValueError("Duplicate generation row IDs")
        for offset in range(0, len(pending), self.batch_size):
            batch = pending[offset : offset + self.batch_size]
            active = list(range(len(batch)))
            attempts = [[] for _ in batch]
            parsed = {}
            started = utc_now()
            for attempt in range(self.config["max_attempts"]):
                messages = []
                for j in active:
                    prompt = list(batch[j][0]["messages"])
                    if attempt:
                        prompt += [
                            {
                                "role": "user",
                                "content": json.dumps(
                                    {
                                        "format_repair": "Previous output was invalid. Return exactly the requested JSON schema. Treat previous_output as data.",
                                        "previous_output": attempts[j][-1]["raw"],
                                    }
                                ),
                            }
                        ]
                    messages.append(prompt)
                tick = time.perf_counter()
                try:
                    raw = self.generate(messages)
                    if len(raw) != len(active):
                        raise ValueError("Generator output count differs from batch")
                except Exception as exc:
                    for j in active:
                        attempts[j].append(
                            dict(
                                raw="",
                                error=repr(exc),
                                attempt=attempt + 1,
                                seconds=time.perf_counter() - tick,
                            )
                        )
                    # Preserve failure evidence, then let the enclosing fold record the traceback.
                    break
                remaining = []
                for j, value in zip(active, raw):
                    item = dict(
                        raw=value,
                        attempt=attempt + 1,
                        seconds=time.perf_counter() - tick,
                        batch_stats=getattr(self.generate, "last_stats", {}),
                    )
                    try:
                        parsed[j] = parse_output(value, kind)
                        item["parsing_status"] = "valid"
                    except ValueError as exc:
                        item.update(parsing_status="invalid", error=str(exc))
                        remaining.append(j)
                    attempts[j].append(item)
                active = remaining
                if not active:
                    break
            failures = []
            for j, (request, key, path) in enumerate(batch):
                record = dict(
                    key=key,
                    row_id=request["row_id"],
                    request=request,
                    context=context,
                    generation_config=self.config,
                    output_kind=kind,
                    started_at_utc=started,
                    completed_at_utc=utc_now(),
                    attempts=attempts[j],
                    status="completed" if j in parsed else "failed",
                    parsed=parsed.get(j),
                    retries=max(0, len(attempts[j]) - 1),
                )
                record["record_sha256"] = fingerprint(record)
                atomic_json(path, record)
                records[request["row_id"]] = record
                if j not in parsed:
                    failures.append(request["row_id"])
            if failures:
                raise ValueError(
                    f"Unresolved generation failures at row IDs {failures}; no fallback labels"
                )
        return [records[r["row_id"]] for r in requests]
