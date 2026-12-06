"""Batched local Hugging Face generation and validated, resumable JSON records."""

import json
import os
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

from ..runtime import release
from ..utils import fingerprint, read_json, utc_now, write_json
from .prompts import PARSER_VERSION, PROMPT_REVISION, parse_output


def generation_spec(config):
    """Decoder, parser and template identity stored in every generation cache key."""
    model = config["generator"]
    return dict(
        generator=model,
        max_input_tokens=config["max_input_tokens"],
        max_new_tokens=config["max_new_tokens"],
        max_attempts=config["max_attempts"],
        generation_batch_size=config.get("generation_batch_size", 1),
        parser_version=PARSER_VERSION,
        prompt_version=PROMPT_REVISION,
        decoding=dict(
            do_sample=False,
            num_beams=1,
            use_cache=True,
            seed=42,
            dtype=model.get("dtype", "float16"),
            attention=model.get("attention", "sdpa"),
            sdpa_backend=model.get("sdpa_backend", "math"),
            enable_thinking=model.get("enable_thinking", False),
            eos_policy=model.get("eos_policy", "tokenizer_and_model"),
        ),
        cublas_workspace_config=":4096:8",
    )


def model_class(loader):
    from transformers import AutoModelForCausalLM, Qwen3_5ForCausalLM

    classes = {
        "qwen3_5_text": Qwen3_5ForCausalLM,
        "auto_causal_lm": AutoModelForCausalLM,
    }
    if loader not in classes:
        raise ValueError(f"Unsupported text-only loader: {loader}")
    return classes[loader]


def stop_token_ids(model, tokenizer):
    """Honor chat EOS even when a text-only model config contains only base EOS."""
    values = []
    for source in (
        getattr(model, "generation_config", None),
        getattr(model, "config", None),
        tokenizer,
    ):
        value = getattr(source, "eos_token_id", None)
        values.extend(
            value
            if isinstance(value, (tuple, list))
            else []
            if value is None
            else [value]
        )
    if not values or any(type(v) is not int or v < 0 for v in values):
        raise ValueError("Verified integer EOS token IDs are required")
    return sorted(set(values))


class FiniteLogitsProcessor:
    """Fail on numerical errors instead of allowing argmax to fabricate decisions."""

    def __init__(self):
        self.checks = 0

    def __call__(self, input_ids, scores):
        import torch

        self.checks += 1
        # -inf can legitimately mask forbidden tokens in another logits processor.
        if (
            torch.isnan(scores).any()
            or torch.isposinf(scores).any()
            or not torch.isfinite(scores).any(dim=-1).all()
        ):
            raise FloatingPointError(
                "Nonfinite generation logits; FP16 smoke/inference failed"
            )
        return scores


def environment_failure(exc):
    """Import, checkpoint-load and CUDA errors are not malformed model JSON.

    A second attempt will not create the missing operator or a GPU. The caller
    keeps the original exception and its traceback.
    """
    if isinstance(
        exc,
        (ImportError, ModuleNotFoundError, OSError, MemoryError, FileNotFoundError, ArithmeticError),
    ):
        return True
    if type(exc).__name__ in {"OutOfMemoryError", "AcceleratorError"}:
        return True
    if isinstance(exc, RuntimeError):
        return True
    text = str(exc)
    return isinstance(exc, ValueError) and any(
        marker in text
        for marker in (
            "Incomplete pretrained",
            "context budget",
            "native BF16",
            "sm_75",
            "CUDA",
        )
    )


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_json(temporary, value)
    temporary.replace(path)


def generation_diagnostics(output):
    """Inspect cached attempts without model inference; never expose raw text to console."""
    import csv

    output = Path(output)
    rows, corrupt = [], []
    for folder in (
        output / "cache/label_free",
        output / "cache/predictions",
        output / "smoke/cache",
    ):
        for path in sorted(folder.glob("*.json")):
            try:
                record = read_json(path)
                digest = record.pop("record_sha256")
                if fingerprint(record) != digest:
                    raise ValueError("Cache signature mismatch")
                for attempt in record["attempts"]:
                    rows.append(
                        dict(
                            cache_file=str(path.relative_to(output)),
                            row_id=record["row_id"],
                            output_kind=record["output_kind"],
                            status=record["status"],
                            attempt=attempt["attempt"],
                            attempt_in_invocation=attempt.get("attempt_in_invocation"),
                            parsing_status=attempt.get("parsing_status"),
                            error=attempt.get("error"),
                            generated_token_count=attempt.get("generated_token_count"),
                            truncated=attempt.get("truncated"),
                            stop_reason=attempt.get("stop_reason"),
                            thinking_markers_in_output=attempt.get(
                                "thinking_markers_in_output"
                            ),
                            raw=attempt["raw"],
                            raw_with_special_tokens=attempt.get(
                                "raw_with_special_tokens"
                            ),
                        )
                    )
            except (ValueError, KeyError) as exc:
                corrupt.append(dict(path=str(path), error=repr(exc)))
    fields = [
        "cache_file",
        "row_id",
        "output_kind",
        "status",
        "attempt",
        "attempt_in_invocation",
        "parsing_status",
        "error",
        "generated_token_count",
        "truncated",
        "stop_reason",
        "thinking_markers_in_output",
        "raw",
        "raw_with_special_tokens",
    ]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "generation_attempts.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(
        attempts=len(rows),
        invalid_json=sum(r["parsing_status"] == "invalid" for r in rows),
        inference_errors=sum(r["parsing_status"] == "inference_error" for r in rows),
        truncated_attempts=sum(r["truncated"] is True for r in rows),
        thinking_outputs=sum(r["thinking_markers_in_output"] is True for r in rows),
        unknown_token_counts=sum(r["generated_token_count"] is None for r in rows),
        corrupt_cache_files=corrupt,
    )
    atomic_json(output / "generation_diagnostics.json", summary)
    return summary


class HuggingFaceGenerator:
    """One model on one CUDA GPU; no APIs, training, or automatic checkpoint search."""

    def __init__(self, config, cache_dir):
        self.config, self.cache_dir = config, str(cache_dir)
        self.model = self.tokenizer = None
        self.last_stats = {}
        self.last_rows = []
        self.loading_info = {}

    def _load(self):
        if self.model is not None:
            return
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError(
                "Phase 4 generation requires a CUDA GPU. Smoke and corpus runs are intended for the Kaggle T4 session, not the local Mac."
            )
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise RuntimeError(
                "Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before launching the GPU subprocess"
            )
        checkpoint = self.config["generator"]
        dtype = getattr(torch, checkpoint.get("dtype", "float16"))
        capability = torch.cuda.get_device_capability(0)
        if dtype == torch.bfloat16 and capability[0] < 8:
            raise ValueError(
                "T4/Turing does not support native BF16; use the registered FP16 configuration"
            )
        if capability == (7, 5) and "sm_75" not in torch.cuda.get_arch_list():
            raise RuntimeError(
                "Installed PyTorch CUDA wheel does not include T4 sm_75 support"
            )
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        local = snapshot_download(
            checkpoint["model_id"],
            revision=checkpoint["revision"],
            token=False,
            cache_dir=self.cache_dir,
            allow_patterns=[
                "*.json",
                "*.jinja",
                "*.safetensors",
                "*.txt",
                "*.model",
                "LICENSE*",
            ],
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            local, padding_side="left", trust_remote_code=False, local_files_only=True
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        model, loading = model_class(
            checkpoint.get("loader", "auto_causal_lm")
        ).from_pretrained(
            local,
            dtype=dtype,
            attn_implementation=checkpoint.get("attention", "sdpa"),
            trust_remote_code=False,
            local_files_only=True,
            use_kernels=False,
            output_loading_info=True,
        )
        if (
            loading.get("missing_keys")
            or loading.get("mismatched_keys")
            or loading.get("error_msgs")
        ):
            raise ValueError(f"Incomplete pretrained text weights: {loading}")
        self.loading_info = loading
        self.model = model.to("cuda").eval()
        self.model.requires_grad_(False)
        self.loading_info.update(
            model_class=type(self.model).__name__,
            parameter_dtype=str(next(self.model.parameters()).dtype),
            capability=list(capability),
            use_kernels=False,
            eos_token_ids=stop_token_ids(self.model, self.tokenizer),
            tokenizer_eos_token_id=self.tokenizer.eos_token_id,
        )
        torch.cuda.reset_peak_memory_stats()

    def __call__(self, messages):
        import torch

        self._load()
        self.last_rows = []
        self.last_stats = {}
        prompts = [
            self.tokenizer.apply_chat_template(
                item,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.config["generator"].get("enable_thinking", False),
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
        checker = FiniteLogitsProcessor()
        eos_ids = stop_token_ids(self.model, self.tokenizer)
        backend = self.config["generator"].get("sdpa_backend", "math")
        attention_context = (
            torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
            if backend == "math"
            else nullcontext()
        )
        with torch.inference_mode(), attention_context:
            output = self.model.generate(
                **encoded,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                max_new_tokens=self.config["max_new_tokens"],
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=eos_ids,
                logits_processor=[checker],
            )
        torch.cuda.synchronize()
        generated = output[:, encoded["input_ids"].shape[1] :]
        eos = set(eos_ids)
        trimmed = []
        for i, row in enumerate(generated.tolist()):
            position = next((j for j, token in enumerate(row) if token in eos), None)
            count = len(row) if position is None else position + 1
            ended = position is not None
            trimmed.append(row[:count])
            self.last_rows.append(
                dict(
                    input_token_count=int(encoded["attention_mask"][i].sum().item()),
                    generated_token_count=count,
                    ended_with_eos=ended,
                    truncated=not ended and count >= self.config["max_new_tokens"],
                    stop_reason="eos"
                    if ended
                    else "max_new_tokens"
                    if count >= self.config["max_new_tokens"]
                    else "other",
                )
            )
        decoded = self.tokenizer.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        raw_special = self.tokenizer.batch_decode(
            trimmed, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        for detail, raw in zip(self.last_rows, raw_special):
            detail.update(
                raw_with_special_tokens=raw,
                thinking_markers_in_output="<think>" in raw or "</think>" in raw,
            )
        self.last_stats = {
            "batch_rows": len(messages),
            "padded_input_tokens": encoded["input_ids"].numel(),
            "generated_tokens_including_batch_padding": generated.numel(),
            "seconds": time.perf_counter() - started,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "finite_logits_checks": checker.checks,
            "dtype": self.config["generator"].get("dtype", "float16"),
            "sdpa_backend": backend,
            "enable_thinking": self.config["generator"].get("enable_thinking", False),
            "eos_token_ids": eos_ids,
        }
        return decoded

    def close(self):
        self.model = self.tokenizer = None
        release()


class JsonEngine:
    """Cache keys include the full request, decoding, checkpoint and fitting context.

    Invalid results are retried once with a format-only repair, then fail closed.
    A resumed failure gets a new bounded invocation; previous attempts remain in the record.
    """

    def __init__(self, generate, config, cache_dir, *, batch_size=2, resume=True):
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        self.generate = generate
        self.config = dict(
            config, parser_version=PARSER_VERSION, prompt_version=PROMPT_REVISION
        )
        self.cache_dir, self.batch_size, self.resume = (
            Path(cache_dir),
            batch_size,
            resume,
        )
        self.cache_hits = 0

    def _persist_batch(self, batch, attempts, parsed, context, kind, started):
        records, failures = {}, []
        for j, (request, key, path, previous) in enumerate(batch):
            record = dict(
                key=key,
                row_id=request["row_id"],
                request=request,
                context=context,
                generation_config=self.config,
                output_kind=kind,
                started_at_utc=previous["started_at_utc"] if previous else started,
                completed_at_utc=utc_now(),
                invocations=previous.get("invocations", 1) + 1 if previous else 1,
                attempts=attempts[j],
                status="completed" if j in parsed else "failed",
                parsed=parsed.get(j),
                retries=sum(
                    a.get("attempt_in_invocation", a["attempt"]) > 1 for a in attempts[j]
                ),
            )
            record["record_sha256"] = fingerprint(record)
            atomic_json(path, record)
            records[request["row_id"]] = record
            if j not in parsed:
                failures.append(request["row_id"])
        return records, failures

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
                    pending.append((request, key, path, stored))
                    continue
                if (
                    parse_output(stored["attempts"][-1]["raw"], kind)
                    != stored["parsed"]
                ):
                    raise ValueError("Cached output differs from parsed generation")
                records[request["row_id"]] = stored
                self.cache_hits += 1
            else:
                pending.append((request, key, path, None))
        if len({r["row_id"] for r in requests}) != len(requests):
            raise ValueError("Duplicate generation row IDs")
        for offset in range(0, len(pending), self.batch_size):
            batch = pending[offset : offset + self.batch_size]
            active = list(range(len(batch)))
            attempts = [
                list(previous["attempts"]) if previous else []
                for _, _, _, previous in batch
            ]
            parsed = {}
            started = utc_now()
            for attempt in range(self.config["max_attempts"]):
                messages = []
                for j in active:
                    prompt = list(batch[j][0]["messages"])
                    if attempts[j] and attempts[j][-1].get("raw"):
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
                    stack = traceback.format_exc()
                    for j in active:
                        attempts[j].append(
                            dict(
                                raw="",
                                error=repr(exc),
                                traceback=stack,
                                attempt=len(attempts[j]) + 1,
                                attempt_in_invocation=attempt + 1,
                                parsing_status="inference_error",
                                generated_token_count=None,
                                truncated=None,
                                seconds=time.perf_counter() - tick,
                            )
                        )
                    if environment_failure(exc):
                        saved, _ = self._persist_batch(
                            batch, attempts, parsed, context, kind, started
                        )
                        records.update(saved)
                        raise
                    continue
                remaining = []
                row_details = getattr(self.generate, "last_rows", [])
                for batch_row, (j, value) in enumerate(zip(active, raw)):
                    item = dict(
                        raw=value,
                        attempt=len(attempts[j]) + 1,
                        attempt_in_invocation=attempt + 1,
                        seconds=time.perf_counter() - tick,
                        batch_stats=getattr(self.generate, "last_stats", {}),
                        generated_token_count=None,
                        truncated=None,
                    )
                    if len(row_details) == len(active):
                        item.update(row_details[batch_row])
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
            saved, failures = self._persist_batch(
                batch, attempts, parsed, context, kind, started
            )
            records.update(saved)
            if failures:
                raise ValueError(
                    f"Unresolved generation failures at row IDs {failures}; no fallback labels"
                )
        return [records[r["row_id"]] for r in requests]
