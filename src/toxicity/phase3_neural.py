"""Backbone-matched DeBERTa ablation with training-internal epoch selection.

Every fold reinitializes the public checkpoint and head. An internal grouped
stopping split chooses an epoch; a fresh refit uses all outer fitting rows.
"""

import hashlib
import logging
import math
import os
import random
import time

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from .data import CULTURES, sha256
from .metrics import evaluate
from .phase2_core import grouped_folds
from .phase3_core import check_probabilities, fingerprint, read_json
from .phase3_encoders import device, release, snapshot
from .utils import write_json

LOGGER = logging.getLogger(__name__)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if device() == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False


def freeze_layers(model, adaptation):
    if adaptation not in ("frozen", "last2", "full"):
        raise ValueError("Unregistered adaptation")
    model.requires_grad_(True)
    if adaptation != "full":
        model.deberta.requires_grad_(False)
        if adaptation == "last2":
            for layer in model.deberta.encoder.layer[-2:]:
                layer.requires_grad_(True)
    return {name: p.numel() for name, p in model.named_parameters() if p.requires_grad}


def load_model(study, adaptation, conditioned=False, seed=42):
    seed_all(seed)
    local = snapshot(study, "deberta")
    tokenizer = AutoTokenizer.from_pretrained(
        local, trust_remote_code=False, local_files_only=True
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        local,
        num_labels=1 if conditioned else 5,
        problem_type="multi_label_classification",
        dtype=torch.float32,
        trust_remote_code=False,
        local_files_only=True,
    ).to(device())
    trainable = freeze_layers(model, adaptation)
    info = {
        "model_class": type(model).__name__,
        "pooler": str(model.pooler),
        "dropout": str(model.dropout),
        "classifier": str(model.classifier),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(trainable.values()),
        "trainable_parameter_names": trainable,
        "checkpoint": study.manifest["models"]["deberta"],
        "device": device(),
        "dtype": "float32",
        "seed": seed,
        "adaptation": adaptation,
        "conditioned": conditioned,
    }
    return tokenizer, model, info


def expand_views(texts, labels, conditioned):
    """Expand only AFTER splitting original texts; culture-major within each text."""
    if not conditioned:
        return list(texts), None, np.asarray(labels, dtype=np.float32)
    first = [f"Culture: {c}" for _ in texts for c in CULTURES]
    second = [t for t in texts for _ in CULTURES]
    return first, second, np.asarray(labels, dtype=np.float32).reshape(-1, 1)


def tokenize(tokenizer, texts, labels, conditioned, max_length):
    first, second, targets = expand_views(texts, labels, conditioned)
    original = tokenizer(first, text_pair=second, truncation=False)
    lengths = [len(x) for x in original["input_ids"]]
    if max(lengths) > max_length:
        raise ValueError(
            "Registered max_length insufficient; stop rather than silently truncate"
        )
    return (
        original,
        targets,
        {
            "max_tokens": max(lengths),
            "p50_tokens": float(np.median(lengths)),
            "sequences": len(targets),
            "token_count_per_epoch": sum(lengths),
            "truncated_sequences": 0,
        },
    )


def batch_inputs(tokenizer, tokens, indices):
    batch = [{key: values[int(i)] for key, values in tokens.items()} for i in indices]
    return tokenizer.pad(batch, padding=True, return_tensors="pt").to(device())


def infer(model, tokenizer, tokens, targets, conditioned, batch_size=8):
    model.eval()
    chunks = []
    total_loss = 0.0
    start = time.perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(targets), batch_size):
            ids = np.arange(offset, min(offset + batch_size, len(targets)))
            batch = batch_inputs(tokenizer, tokens, ids)
            truth = torch.as_tensor(targets[ids], device=device())
            logits = model(**batch).logits
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, truth)
            total_loss += float(loss.item()) * len(ids)
            chunks.append(torch.sigmoid(logits).cpu().numpy())
    probs = (
        np.concatenate(chunks).reshape(-1, 5) if conditioned else np.concatenate(chunks)
    )
    check_probabilities(probs, len(targets) // 5 if conditioned else len(targets))
    return probs, total_loss / len(targets), time.perf_counter() - start


def optimizer_groups(model, spec):
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        encoder = name.startswith("deberta.")
        decay = not (
            name.endswith("bias") or "LayerNorm" in name or "layer_norm" in name
        )
        key = (encoder, decay)
        groups.setdefault(key, []).append(p)
    return [
        {
            "params": params,
            "lr": spec["encoder_lr"] if encoder else spec["head_lr"],
            "weight_decay": spec["weight_decay"] if decay else 0.0,
        }
        for (encoder, decay), params in groups.items()
    ]


def train_fit(
    study,
    identifier,
    fit_name,
    fit_ids,
    adaptation,
    conditioned,
    seed,
    epochs,
    stop_ids=None,
):
    """Resume at epoch boundaries, including optimizer, schedule and RNG state."""
    spec = study.manifest["neural"]
    start = time.perf_counter()
    if device() == "cuda":
        torch.cuda.reset_peak_memory_stats()
    tokenizer, model, info = load_model(study, adaptation, conditioned, seed)
    tokens, targets, stats = tokenize(
        tokenizer,
        study.all_texts[fit_ids],
        study.all_y[fit_ids],
        conditioned,
        spec["max_length"],
    )
    stop_data = None
    if stop_ids is not None:
        stop_data = tokenize(
            tokenizer,
            study.all_texts[stop_ids],
            study.all_y[stop_ids],
            conditioned,
            spec["max_length"],
        )
    steps_per_epoch = math.ceil(len(targets) / spec["effective_batch_size"])
    optimizer = torch.optim.AdamW(optimizer_groups(model, spec))
    total_steps = steps_per_epoch * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, math.ceil(spec["warmup_ratio"] * total_steps), total_steps
    )
    checkpoint = study.output / f"cache/training/{identifier}-{fit_name}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    config_key = fingerprint(
        {
            "manifest": study.manifest_hash,
            "id": identifier,
            "fit_ids": fit_ids.tolist(),
            "stop_ids": None if stop_ids is None else stop_ids.tolist(),
            "epochs": epochs,
            "seed": seed,
        }
    )
    curves = []
    first_epoch = 0
    elapsed_before = 0.0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["config_key"] != config_key:
            raise ValueError("Training resume configuration mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        curves = state["curves"]
        first_epoch = state["epoch"]
        elapsed_before = state["elapsed_seconds"]
        torch.set_rng_state(state["torch_rng"])
        if device() == "mps":
            torch.mps.set_rng_state(state["device_rng"])
        if device() == "cuda":
            torch.cuda.set_rng_state(state["device_rng"])
        del state
    for epoch in range(first_epoch, epochs):
        tick = time.perf_counter()
        model.train()
        order = np.random.RandomState(seed + epoch).permutation(len(targets))
        total_loss = 0.0
        seen = 0
        for offset in range(0, len(order), spec["effective_batch_size"]):
            chunk = order[offset : offset + spec["effective_batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            for micro in range(0, len(chunk), spec["micro_batch_size"]):
                ids = chunk[micro : micro + spec["micro_batch_size"]]
                batch = batch_inputs(tokenizer, tokens, ids)
                truth = torch.as_tensor(targets[ids], device=device())
                output = model(**batch, labels=truth)
                loss = output.loss
                if output.logits.shape != truth.shape or not torch.isfinite(loss):
                    raise ValueError("Invalid neural shape/loss")
                (loss * len(ids) / len(chunk)).backward()
                total_loss += float(loss.detach().item()) * len(ids)
                seen += len(ids)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                spec["gradient_clip_norm"],
            )
            optimizer.step()
            scheduler.step()
        record = {
            "epoch": epoch + 1,
            "train_loss_dropout_on": total_loss / seen,
            "optimizer_steps": steps_per_epoch,
            "processed_sequences": seen,
            "processed_tokens": stats["token_count_per_epoch"],
            "learning_rates_after_epoch": scheduler.get_last_lr(),
            "train_seconds": time.perf_counter() - tick,
        }
        if stop_data is not None:
            stop_probs, stop_loss, seconds = infer(
                model, tokenizer, *stop_data[:2], conditioned
            )
            record.update(
                stopping_loss=stop_loss,
                stopping_f1=evaluate(
                    study.all_y[stop_ids], (stop_probs >= 0.5).astype(int)
                ),
                stopping_inference_seconds=seconds,
            )
        curves.append(record)
        LOGGER.debug(
            "%s %s epoch %d: loss %.5f, stop %s",
            identifier,
            fit_name,
            epoch + 1,
            record["train_loss_dropout_on"],
            record.get("stopping_loss"),
        )
        elapsed = elapsed_before + time.perf_counter() - start
        rng = (
            torch.mps.get_rng_state()
            if device() == "mps"
            else torch.cuda.get_rng_state()
            if device() == "cuda"
            else torch.get_rng_state()
        )
        temp = checkpoint.with_suffix(".tmp")
        torch.save(
            {
                "config_key": config_key,
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "curves": curves,
                "elapsed_seconds": elapsed,
                "torch_rng": torch.get_rng_state(),
                "device_rng": rng,
            },
            temp,
        )
        temp.replace(checkpoint)
        write_json(
            study.output / f"training_curves/{identifier}-{fit_name}.json",
            {
                "info": info,
                "token_statistics": stats,
                "epochs": curves,
                "fit_row_ids": fit_ids.tolist(),
                "stopping_row_ids": None if stop_ids is None else stop_ids.tolist(),
            },
        )
    elapsed = elapsed_before + time.perf_counter() - start
    with checkpoint.open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    meta = {
        "info": info,
        "token_statistics": stats,
        "curves": curves,
        "runtime_seconds": elapsed,
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_path": str(checkpoint.relative_to(study.output)),
        "optimizer_steps": steps_per_epoch * epochs,
        "epochs": epochs,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated()
        if device() == "cuda"
        else None,
        "mps_driver_allocated_bytes_after_fit": torch.mps.driver_allocated_memory()
        if device() == "mps"
        else None,
        "memory_note": "Apple driver allocation sampled after fit, not a measured peak GPU allocation",
    }
    return tokenizer, model, meta, checkpoint


def evaluate_neural(study, adaptation, conditioned=False, seed=42):
    identifier = (
        f"deberta-{adaptation}"
        + ("-culture" if conditioned else "-five")
        + f"-seed{seed}"
    )
    cfg = {
        "kind": "neural",
        "adaptation": adaptation,
        "conditioned": conditioned,
        "seed": seed,
        "checkpoint": study.manifest["models"]["deberta"],
        "training": study.manifest["neural"],
    }
    cached = study.cached(identifier, cfg)
    if cached:
        return cached
    write_json(
        study.output / f"configurations/{identifier}.json",
        {
            "status": "partially_executed",
            "config_id": identifier,
            "config": cfg,
            "manifest_sha256": study.manifest_hash,
        },
    )
    start = time.perf_counter()
    oof = np.full(study.y.shape, np.nan)
    records = []
    for fold in range(5):
        directory = study.output / f"folds/{identifier}"
        directory.mkdir(parents=True, exist_ok=True)
        result_path = directory / f"{fold}.json"
        pred_path = directory / f"{fold}.npz"
        fit, val = (
            np.flatnonzero(study.folds != fold),
            np.flatnonzero(study.folds == fold),
        )
        fit_ids = study.ids[fit]
        val_ids = study.ids[val]
        if result_path.exists():
            record = read_json(result_path)
            if (
                record["manifest_sha256"] != study.manifest_hash
                or sha256(pred_path) != record["prediction_sha256"]
            ):
                raise ValueError("Fold resume mismatch")
            with np.load(pred_path) as z:
                if not np.array_equal(z["row_ids"], val_ids):
                    raise ValueError("Fold prediction row mismatch")
                oof[val] = z["probabilities"]
            records.append(record)
            continue
        inner = grouped_folds(study.y[fit], study.groups[fit], 5)
        stop_ids = fit_ids[inner == 0]
        train_ids = fit_ids[inner != 0]
        if set(study.groups[fit][inner == 0]) & set(study.groups[fit][inner != 0]):
            raise ValueError("Internal group leakage")
        write_json(
            study.output / f"splits/{identifier}-fold{fold}.json",
            {
                "outer_fit": fit_ids.tolist(),
                "outer_validation": val_ids.tolist(),
                "inner_fit": train_ids.tolist(),
                "inner_stop": stop_ids.tolist(),
                "unit": "original near-duplicate text group; expansion occurs after split",
            },
        )
        tok, model, stop_meta, checkpoint = train_fit(
            study,
            identifier,
            f"fold{fold}-stop",
            train_ids,
            adaptation,
            conditioned,
            seed,
            study.manifest["neural"]["max_epochs"],
            stop_ids,
        )
        epoch = min(
            stop_meta["curves"], key=lambda c: (c["stopping_loss"], c["epoch"])
        )["epoch"]
        del tok, model
        checkpoint.unlink()
        release()
        tok, model, meta, checkpoint = train_fit(
            study,
            identifier,
            f"fold{fold}-refit",
            fit_ids,
            adaptation,
            conditioned,
            seed,
            epoch,
        )
        tokens, targets, _ = tokenize(
            tok,
            study.all_texts[fit_ids],
            study.all_y[fit_ids],
            conditioned,
            study.manifest["neural"]["max_length"],
        )
        pt, train_loss, train_seconds = infer(model, tok, tokens, targets, conditioned)
        tokens, targets, _ = tokenize(
            tok,
            study.all_texts[val_ids],
            study.all_y[val_ids],
            conditioned,
            study.manifest["neural"]["max_length"],
        )
        pv, val_loss, val_seconds = infer(model, tok, tokens, targets, conditioned)
        oof[val] = pv
        np.savez_compressed(
            pred_path,
            row_ids=val_ids,
            probabilities=pv,
            train_row_ids=fit_ids,
            train_probabilities=pt,
        )
        record = {
            "fold": fold,
            "train": evaluate(study.y[fit], (pt >= 0.5).astype(int)),
            "validation": evaluate(study.y[val], (pv >= 0.5).astype(int)),
            "training_loss_eval_mode": train_loss,
            "validation_loss": val_loss,
            "selected_epoch": epoch,
            "selection_criterion": "minimum internal stopping BCE, earliest tie",
            "stop_fit": stop_meta,
            "refit": meta,
            "train_inference_seconds": train_seconds,
            "validation_inference_seconds": val_seconds,
            "manifest_sha256": study.manifest_hash,
            "prediction_sha256": sha256(pred_path),
        }
        write_json(result_path, record)
        records.append(record)
        LOGGER.info(
            "%s fold %d: F1 %.4f", identifier, fold, record["validation"]["macro_f1"]
        )
        del tok, model
        checkpoint.unlink()
        release()
    return study.save_result(
        identifier,
        cfg,
        oof,
        records,
        sum(
            r["stop_fit"]["runtime_seconds"]
            + r["refit"]["runtime_seconds"]
            + r["train_inference_seconds"]
            + r["validation_inference_seconds"]
            for r in records
        ),
        wall_seconds_current_invocation=time.perf_counter() - start,
    )


def smoke(study):
    study.prior("09")
    original_device = read_json(study.output / "environment.json")["device"]
    path = study.output / (
        "smoke_neural.json"
        if device() == original_device
        else f"smoke_neural-{device()}.json"
    )
    if path.exists():
        return read_json(path)
    results = []
    for conditioned in (False, True):
        tokenizer, model, info = load_model(study, "full", conditioned)
        tokens, targets, stats = tokenize(
            tokenizer, study.texts[:4], study.y[:4], conditioned, 128
        )
        for adaptation in ("frozen", "last2", "full") if not conditioned else ("full",):
            names = freeze_layers(model, adaptation)
            model.train()
            model.zero_grad(set_to_none=True)
            batch = batch_inputs(tokenizer, tokens, np.arange(4))
            truth = torch.as_tensor(targets[:4], device=device())
            tick = time.perf_counter()
            out = model(**batch, labels=truth)
            expected = torch.nn.functional.binary_cross_entropy_with_logits(
                out.logits, truth
            )
            if not torch.allclose(out.loss, expected):
                raise ValueError("Official loss is not BCEWithLogitsLoss")
            out.loss.backward()
            if any(
                p.grad is not None
                for p in model.deberta.parameters()
                if not p.requires_grad
            ):
                raise ValueError("Frozen encoder received gradients")
            if not any(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in model.classifier.parameters()
            ):
                raise ValueError("Missing classifier gradients")
            elapsed = time.perf_counter() - tick
            results.append(
                {
                    "adaptation": adaptation,
                    "conditioned": conditioned,
                    "trainable_parameters": sum(names.values()),
                    "total_parameters": info["total_parameters"],
                    "loss": float(out.loss.item()),
                    "shape": list(out.logits.shape),
                    "forward_backward_seconds_batch4": elapsed,
                    "trainable_parameter_names": names,
                    "finite_loss_and_head_gradients": True,
                    "frozen_gradients_absent": True,
                }
            )
        if conditioned:
            p, _, _ = infer(model, tokenizer, tokens, targets, True)
            if p.shape != (4, 5):
                raise ValueError("Culture reconstruction failed")
        del model
        release()
    estimate = sum(
        r["forward_backward_seconds_batch4"] * 4 * 40 * 5 * 2 * 5
        for r in results
        if not r["conditioned"]
    )
    result = {
        "status": "smoke_tested",
        "device": device(),
        "performance_estimate": False,
        "tests": results,
        "projected_EXP10_seconds_conservative": estimate,
        "projection": "4 microbatches/step x40 full-fit steps x5 epochs x2 stopping/refit upper bound x5folds per adaptation; warmup/backend compilation makes single-batch estimates approximate",
        "max_tokens_train799": None,
        "nondeterminism": "Seeds fixed; deterministic algorithms warn_only=True. Device/kernel/version-dependent floating point or unimplemented deterministic operations may prevent bitwise CUDA/MPS reproduction.",
    }
    write_json(path, result)
    study.log("neural_smoke_completed", projection_seconds=estimate)
    return result


def run_neural_stage(study, stage):
    if stage == "smoke":
        if os.environ.get("PHASE3_CACHED_REPLAY") == "1":
            return read_json(study.output / "smoke_neural.json")
        return smoke(study)
    previous = {"10A": "09", "10B": "10A", "10C": "10B", "11": "10C"}[stage]
    study.prior(previous)
    adaptation = {"10A": "frozen", "10B": "last2", "10C": "full", "11": "full"}[stage]
    identifier = (
        f"deberta-{adaptation}" + ("-culture" if stage == "11" else "-five") + "-seed42"
    )
    completed_path = study.output / f"configurations/{identifier}.json"
    if (
        completed_path.exists()
        and read_json(completed_path).get("status") == "fully_evaluated"
    ):
        result = evaluate_neural(study, adaptation, stage == "11")
        study.finish(stage, [result["config_id"]])
        return
    if os.environ.get("PHASE3_CACHED_REPLAY") == "1":
        raise ValueError(
            f"EXP-{stage} is incomplete; cached replay will not launch training. Use an explicit training workflow."
        )
    result = smoke(study)
    if device() != "cuda" and result["projected_EXP10_seconds_conservative"] > 4 * 3600:
        raise RuntimeError(
            "Registered compute gate exceeded; use same workflow on CUDA, do not reduce folds"
        )
    if stage == "11":
        full = read_json(study.output / "configurations/deberta-full-five-seed42.json")
        projected = full["runtime_seconds"] * 5
        if device() != "cuda" and projected > 90 * 60:
            study.log("resource_gate_blocked", stage="11", projected_seconds=projected)
            write_json(
                study.output / "stages/EXP-11.json",
                {
                    "status": "not_executed_resource_gate",
                    "projected_seconds": projected,
                    "reason": "Registered 90-minute local projection exceeded; same full folds remain runnable on CUDA",
                },
            )
            raise RuntimeError(
                "Registered EXP11 compute gate exceeded; execute identical workflow on CUDA"
            )
    result = evaluate_neural(study, adaptation, stage == "11")
    study.finish(stage, [result["config_id"]])
