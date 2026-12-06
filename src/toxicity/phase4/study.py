"""Data, immutable registration, fold execution and selection. No work on import."""

import json
import logging
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import CULTURES, binary_matrix, load_test, load_train, sha256
from ..embeddings import encode_qwen
from ..export import export_submission, validate_submission
from ..linear import fit_linear
from ..metrics import evaluate
from ..phase2_core import validate_folds
from ..utils import fingerprint, read_json, utc_now, write_json
from .configuration import contract, runtime_identities, validate_runtime
from .generation import HuggingFaceGenerator, JsonEngine, atomic_json, generation_spec
from .lifecycle import initialize_output
from .prompts import classification_prompt, representation_prompt
from .protocol import CLASSIFIER, REFERENCES, registered_manifest
from .retrieval import RetrievalIndex, unit_vectors, vote

LOGGER = logging.getLogger(__name__)


def signed_record(path, payload):
    payload = dict(payload)
    payload["record_sha256"] = fingerprint(payload)
    atomic_json(path, payload)
    return payload


def read_signed(path):
    value = read_json(path)
    digest = value.pop("record_sha256", None)
    if fingerprint(value) != digest:
        raise ValueError(f"Artifact integrity mismatch: {path}")
    value["record_sha256"] = digest
    return value


def aligned_predictions(path, ids, folds, groups, labels):
    with np.load(path, allow_pickle=False) as z:
        for key, expected in (
            ("row_ids", ids),
            ("fold_ids", folds),
            ("group_ids", groups),
            ("y_true", labels),
        ):
            if not np.array_equal(z[key], expected):
                raise ValueError(f"OOF alignment mismatch: {path}: {key}")
        return binary_matrix(z["predictions"], rows=len(ids))


def prediction_frame(
    ids,
    texts,
    predictions,
    *,
    config,
    revision,
    folds=None,
    labels=None,
    scores=None,
    status="valid",
):
    result = pd.DataFrame(
        {
            "row_id": ids,
            "Input Data": texts,
            "config_id": config,
            "model_revision": revision,
            "Labels": [json.dumps(row.tolist()) for row in binary_matrix(predictions)],
            "parsing_status": status,
        }
    )
    if folds is not None:
        result["fold_id"] = folds
    if labels is not None:
        result["ground_truth"] = [json.dumps(row.tolist()) for row in labels]
    if scores is not None:
        result["scores"] = [json.dumps(row.tolist()) for row in scores]
    return result


class Study:
    def __init__(self, root, config):
        self.root, self.config = Path(root).resolve(), config
        self.output = Path(config["output_dir"]).resolve()
        forbidden = [
            self.root / p
            for p in (
                "data",
                "info",
                "src",
                "notebooks",
                "configs",
                "artifacts/phase1",
                "artifacts/phase2",
                "artifacts/phase3",
                "artifacts/archive",
            )
        ]
        if (
            self.output
            in (self.root, self.root / "artifacts", self.root / "artifacts/phase4")
            or self.root.is_relative_to(self.output)
            or any(self.output.is_relative_to(p) for p in forbidden)
        ):
            raise ValueError("Choose a separate Phase 4 output directory")
        self.manifest = registered_manifest(
            self.root,
            config.get("manifest_path", contract(self.root)[0]["manifest_path"]),
        )
        self.registry = self.manifest["candidates"]
        validate_runtime(config, self.manifest)
        self.train_path = Path(config["train_path"])
        if self.train_path.resolve().is_relative_to(self.output) or Path(
            config["test_path"]
        ).resolve().is_relative_to(self.output):
            raise ValueError("Output must not contain input datasets")
        if sha256(self.train_path) != self.manifest["train_sha256"]:
            raise ValueError("Training data fingerprint changed")
        frame, self.all_y = load_train(self.train_path)
        test_path = Path(config["test_path"])
        if sha256(test_path) != self.manifest["test_sha256"]:
            raise ValueError("Test fingerprint changed")
        test = load_test(test_path)
        if len(test) != 1000 or set(test["Input Data"]) & set(frame["Input Data"]):
            raise ValueError("Test integrity mismatch")
        self.all_texts = frame["Input Data"].to_numpy()
        split_path = self.root / "artifacts/phase3/cv_splits.npz"
        if sha256(split_path) != self.manifest["split_sha256"]:
            raise ValueError("CV folds changed")
        with np.load(split_path) as z:
            self.ids, self.folds, self.groups, y = [
                z[k].copy() for k in ("row_ids", "fold_ids", "group_ids", "y_true")
            ]
        group_path = self.root / "artifacts/phase1/split.json"
        if sha256(group_path) != self.manifest["group_sha256"]:
            raise ValueError("Original near-duplicate groups changed")
        self.all_groups = np.array(read_json(group_path)["group_ids"])
        if (
            len(self.ids) != 799
            or len(np.unique(self.ids)) != 799
            or (self.ids < 0).any()
            or (self.ids >= len(self.all_y)).any()
            or not np.array_equal(y, self.all_y[self.ids])
            or not np.array_equal(self.groups, self.all_groups[self.ids])
        ):
            raise ValueError("CV input alignment changed")
        self.texts, self.y = self.all_texts[self.ids], self.all_y[self.ids]
        validate_folds(self.y, self.groups, self.folds)
        execution, operational = runtime_identities(config)
        self.run_key = fingerprint(dict(manifest=self.manifest, execution=execution))
        # Validate every reference before publishing a registration or copying files.
        self.references = self.load_references(copy=False)
        initialize_output(
            self.output,
            self.manifest,
            dict(run_key=self.run_key, execution=execution, operational=operational),
            split_path,
            resume=config["resume"],
        )
        self._embeddings = {}
        self.generator = HuggingFaceGenerator(config, config["checkpoint_cache"])
        self.label_free = JsonEngine(
            self.generator,
            self.engine_spec(),
            Path(config["cache_dir"]) / "label_free",
            batch_size=config["generation_batch_size"],
            resume=config["resume"],
        )
        self.prediction_engine = JsonEngine(
            self.generator,
            self.engine_spec(),
            Path(config["cache_dir"]) / "predictions",
            batch_size=config["generation_batch_size"],
            resume=config["resume"],
        )
        self.load_references(copy=True)

    def model_revisions(self, cfg):
        models = {"encoder": self.config["encoder"]["revision"]}
        if cfg["kind"] not in ("uniform", "weighted"):
            models["generator"] = self.config["generator"]["revision"]
        if cfg["kind"] == "zero":
            models.pop("encoder")
        return json.dumps(models, sort_keys=True)

    def engine_spec(self):
        return generation_spec(self.config) | {"run_key": self.run_key}

    def log(self, method, event, **fields):
        path = self.output / method / "execution.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    dict(at_utc=utc_now(), event=event, **fields), ensure_ascii=False
                )
                + "\n"
            )

    def load_references(self, *, copy=True):
        refs = {}
        for name, (phase, identifier) in REFERENCES.items():
            paths = [
                self.root / f"artifacts/{phase}/{folder}/{identifier}.{ext}"
                for folder, ext in (("configurations", "json"), ("predictions", "npz"))
            ]
            for path in paths:
                if (
                    sha256(path)
                    != self.manifest["reference_sha256"][
                        str(path.relative_to(self.root))
                    ]
                ):
                    raise ValueError(f"Reference changed: {path}")
                if copy:
                    target = self.output / "references" / name / path.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        shutil.copyfile(path, target)
                    elif sha256(target) != sha256(path):
                        raise ValueError("Copied reference changed")
            pred = aligned_predictions(
                paths[1], self.ids, self.folds, self.groups, self.y
            )
            record = read_json(paths[0])
            mean = np.mean(
                [
                    evaluate(self.y[self.folds == f], pred[self.folds == f])["macro_f1"]
                    for f in range(5)
                ]
            )
            if not np.isclose(mean, record["mean_cv_f1"], atol=1e-12, rtol=0):
                raise ValueError("Reference metric mismatch")
            refs[name] = dict(record=record, predictions=pred)
        return refs

    def encode(self, texts, ids, tag, *, representation=False):
        key = fingerprint(
            dict(
                texts=list(texts),
                ids=list(map(int, ids)),
                representation=representation,
            )
        )
        if key not in self._embeddings:
            import torch

            # Do not keep the causal LLM resident alongside the encoder.
            self.generator.close()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            spec = dict(
                max_length=self.manifest["embeddings"][
                    "representation_max_length"
                    if representation
                    else "original_max_length"
                ],
                batch_size=self.config["representation_batch_size"]
                if representation
                else self.config["embedding_batch_size"],
                dtype=self.manifest["embeddings"]["dtype"],
                pooling=self.manifest["embeddings"]["pooling"],
                instruction=self.manifest["embeddings"]["instruction"],
                study_context=self.run_key,
            )
            self._embeddings[key] = encode_qwen(
                texts,
                ids,
                checkpoint=self.config["encoder"],
                spec=spec,
                cache_dir=Path(self.config["cache_dir"]) / "embeddings",
                checkpoint_cache=self.config["checkpoint_cache"],
                tag=tag,
            )
            self.log(
                "resources",
                "embedding_ready",
                tag=tag,
                rows=len(ids),
                batch_size=spec["batch_size"],
                seconds=time.perf_counter() - started,
                cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated()
                if torch.cuda.is_available()
                else None,
                cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved()
                if torch.cuda.is_available()
                else None,
            )
        return self._embeddings[key]

    def representations(self, texts, ids, kind, method):
        requests = [
            dict(row_id=int(i), messages=representation_prompt(t, kind))
            for i, t in zip(ids, texts)
        ]
        records = self.label_free.run(
            requests, kind, context={"scope": "label_free", "kind": kind}
        )
        path = (
            self.output
            / method
            / ("generated_norms.jsonl" if kind == "norms" else "generated_frames.jsonl")
        )
        # Snapshot includes stable row IDs and texts; per-row caches retain raw attempts.
        mode = "a" if path.exists() else "w"
        seen = set()
        if path.exists():
            seen = {json.loads(line)["key"] for line in path.read_text().splitlines()}
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open(mode, encoding="utf-8") as stream:
            for i, t, record in zip(ids, texts, records):
                if record["key"] not in seen:
                    snapshot = dict(
                        record,
                        row_id=int(i),
                        text=t,
                        representation_kind=kind,
                        dataset="test" if int(i) >= len(self.all_y) else "train",
                        original_row_id=int(i) - len(self.all_y)
                        if int(i) >= len(self.all_y)
                        else int(i),
                    )
                    snapshot["cache_record_sha256"] = snapshot.pop("record_sha256")
                    snapshot["record_sha256"] = fingerprint(snapshot)
                    stream.write(
                        json.dumps(
                            snapshot,
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
        return [r["parsed"] for r in records]

    def predict_partition(
        self,
        cfg,
        *,
        fit_ids,
        fit_groups,
        fit_texts,
        fit_y,
        query_ids,
        query_groups,
        query_texts,
    ):
        fit_ids, query_ids = np.asarray(fit_ids), np.asarray(query_ids)
        if set(fit_ids.tolist()) & set(query_ids.tolist()) or set(fit_groups) & {
            g for g in query_groups if g is not None
        }:
            raise ValueError("Fitting/query partition or near-duplicate group overlap")
        kind = cfg["kind"]
        method = cfg["method"]
        # Label-free representations can be shared across folds without label leakage.
        query_reps = None
        if kind in ("representation", "combined"):
            rep_kind = cfg["representation"]
            all_ids = np.r_[fit_ids, query_ids]
            all_texts = list(fit_texts) + list(query_texts)
            reps = self.representations(all_texts, all_ids, rep_kind, method)
            order = np.argsort(all_ids)
            canonical = self.encode(
                [
                    json.dumps(reps[j], sort_keys=True, ensure_ascii=False)
                    for j in order
                ],
                all_ids[order],
                rep_kind,
                representation=True,
            )
            encoded = canonical[np.argsort(order)]
            x_fit, x_query = encoded[: len(fit_ids)], encoded[len(fit_ids) :]
            if kind == "combined":
                original = self.encode(
                    np.array(all_texts)[order], all_ids[order], "original"
                )[np.argsort(order)]
                # Each block is independently unit normalized. No final joint normalization.
                x_fit = np.c_[
                    unit_vectors(original[: len(fit_ids)]), unit_vectors(x_fit)
                ]
                x_query = np.c_[
                    unit_vectors(original[len(fit_ids) :]), unit_vectors(x_query)
                ]
            _, scores, _ = fit_linear(
                "semantic", cfg["C"], 1, fit_texts, fit_y, query_texts, x_fit, x_query
            )
            return (scores >= CLASSIFIER["threshold"]).astype(int), scores, [], []

        neighbors = [[] for _ in query_ids]
        if kind != "zero":
            # Canonical row order allows reuse of the same frozen embedding cache across folds.
            all_ids = np.r_[fit_ids, query_ids]
            all_texts = list(fit_texts) + list(query_texts)
            order = np.argsort(all_ids)
            encoded = self.encode(
                np.array(all_texts)[order], all_ids[order], "original"
            )
            lookup = dict(zip(all_ids[order].tolist(), encoded))
            index = RetrievalIndex(
                fit_ids,
                fit_groups,
                fit_texts,
                fit_y,
                np.array([lookup[int(i)] for i in fit_ids]),
            )
            neighbors = [
                index.query(
                    int(i), g, lookup[int(i)], cfg["k"], random=kind == "random"
                )
                for i, g in zip(query_ids, query_groups)
            ]
        if kind in ("uniform", "weighted"):
            scores = np.array([vote(n, kind == "weighted") for n in neighbors])
            return (
                (scores >= CLASSIFIER["threshold"]).astype(int),
                scores,
                neighbors,
                [],
            )
        if kind == "reasoned":
            query_reps = self.representations(
                query_texts, query_ids, cfg["representation"], method
            )
        requests = [
            dict(
                row_id=int(i),
                messages=classification_prompt(
                    t, n, None if query_reps is None else query_reps[j]
                ),
            )
            for j, (i, t, n) in enumerate(zip(query_ids, query_texts, neighbors))
        ]
        context = dict(
            config=cfg,
            fitting=fingerprint(
                dict(ids=fit_ids.tolist(), labels=np.asarray(fit_y).tolist())
            ),
            query_ids=query_ids.tolist(),
        )
        records = self.prediction_engine.run(requests, "labels", context)
        # Binary generations are decisions, not fabricated probabilities.
        return binary_matrix([r["parsed"] for r in records]), None, neighbors, records

    def evaluate(self, cfg, folds=None):
        if cfg not in self.registry:
            raise ValueError("Configuration is not preregistered")
        method, identifier = cfg["method"], cfg["id"]
        directory = self.output / method
        directory.mkdir(parents=True, exist_ok=True)
        result_path = directory / f"configurations/{identifier}.json"
        if result_path.exists():
            result = read_signed(result_path)
            if result["run_key"] != self.run_key:
                raise ValueError("Cached configuration differs from registered runtime")
            prediction_path = directory / f"predictions/{identifier}.npz"
            if sha256(prediction_path) != result["predictions_sha256"]:
                raise ValueError("OOF artifact changed")
            aligned_predictions(
                prediction_path, self.ids, self.folds, self.groups, self.y
            )
            return result
        records = []
        for fold in range(5) if folds is None else folds:
            fit, val = (
                np.flatnonzero(self.folds != fold),
                np.flatnonzero(self.folds == fold),
            )
            key = fingerprint(
                dict(
                    run_key=self.run_key,
                    cfg=cfg,
                    fold=fold,
                    fit=self.ids[fit].tolist(),
                    val=self.ids[val].tolist(),
                )
            )
            path = directory / f"folds/{identifier}/{fold}.json"
            if path.exists():
                cached = read_signed(path)
                if cached["key"] != key:
                    raise ValueError("Cached fold context changed")
                if cached["status"] == "completed":
                    if cached["row_ids"] != self.ids[val].tolist():
                        raise ValueError("Cached fold row alignment changed")
                    binary_matrix(cached["predictions"], rows=len(val))
                    records.append(cached)
                    self.log(
                        method, "fold_cache_hit", config_id=identifier, fold=int(fold)
                    )
                    continue
            started, tick = utc_now(), time.perf_counter()
            self.log(method, "fold_started", config_id=identifier, fold=int(fold))
            try:
                pred, scores, neighbors, generations = self.predict_partition(
                    cfg,
                    fit_ids=self.ids[fit],
                    fit_groups=self.groups[fit],
                    fit_texts=self.texts[fit],
                    fit_y=self.y[fit],
                    query_ids=self.ids[val],
                    query_groups=self.groups[val],
                    query_texts=self.texts[val],
                )
                record = signed_record(
                    path,
                    dict(
                        status="completed",
                        key=key,
                        config_id=identifier,
                        fold=int(fold),
                        started_at_utc=started,
                        completed_at_utc=utc_now(),
                        runtime_seconds=time.perf_counter() - tick,
                        row_ids=self.ids[val].tolist(),
                        predictions=pred.tolist(),
                        scores=None if scores is None else scores.tolist(),
                        neighbors=neighbors,
                        generation_keys=[r["key"] for r in generations],
                        parsing_status=[r["status"] for r in generations],
                        retries=sum(r["retries"] for r in generations),
                        validation=evaluate(self.y[val], pred),
                        cuda=getattr(self.generator, "last_stats", {}),
                    ),
                )
                records.append(record)
                self.log(
                    method,
                    "fold_completed",
                    config_id=identifier,
                    fold=int(fold),
                    seconds=record["runtime_seconds"],
                    generation_cache_hits=self.prediction_engine.cache_hits,
                    representation_cache_hits=self.label_free.cache_hits,
                )
                LOGGER.info("%s fold %d completed", identifier, fold)
            except Exception:
                signed_record(
                    path,
                    dict(
                        status="failed",
                        key=key,
                        config_id=identifier,
                        fold=int(fold),
                        started_at_utc=started,
                        ended_at_utc=utc_now(),
                        traceback=traceback.format_exc(),
                    ),
                )
                self.log(
                    method,
                    "fold_failed",
                    config_id=identifier,
                    fold=int(fold),
                    traceback=traceback.format_exc(),
                )
                raise
        if len(records) != 5:
            return dict(
                config_id=identifier, status="incomplete", folds_completed=len(records)
            )
        pred, scores = np.full(self.y.shape, -1), np.full(self.y.shape, np.nan)
        for r in records:
            mask = self.folds == r["fold"]
            pred[mask] = r["predictions"]
            if r["scores"] is not None:
                scores[mask] = r["scores"]
        binary_matrix(pred, rows=len(self.ids))
        path = directory / f"predictions/{identifier}.npz"
        path.parent.mkdir(exist_ok=True)
        fields = dict(
            row_ids=self.ids,
            fold_ids=self.folds,
            group_ids=self.groups,
            y_true=self.y,
            predictions=pred,
            config_id=np.array(identifier),
        )
        score_available = np.isfinite(scores).all()
        if score_available:
            fields["scores"] = scores
        np.savez_compressed(path, **fields)
        prediction_frame(
            self.ids,
            self.texts,
            pred,
            config=identifier,
            revision=self.model_revisions(cfg),
            folds=self.folds,
            labels=self.y,
            scores=scores if score_available else None,
        ).to_csv(path.with_suffix(".csv"), index=False)
        means = [r["validation"]["macro_f1"] for r in records]
        result = signed_record(
            result_path,
            dict(
                config=cfg,
                config_id=identifier,
                method=method,
                status="fully_evaluated",
                run_key=self.run_key,
                completed_at_utc=utc_now(),
                mean_cv_f1=float(np.mean(means)),
                std_cv_f1=float(np.std(means, ddof=1)),
                per_culture={
                    c: float(
                        np.mean([r["validation"]["per_culture"][c] for r in records])
                    )
                    for c in CULTURES
                },
                pooled_oof=evaluate(self.y, pred),
                runtime_seconds=sum(r["runtime_seconds"] for r in records),
                score_kind="neighbor vote fractions (uncalibrated)"
                if cfg["kind"] in ("uniform", "weighted")
                else "LR probabilities"
                if score_available
                else "unavailable: binary generative decisions only",
                predictions_sha256=sha256(path),
                estimate_role="reused grouped-CV selection score, not independent evaluation",
            ),
        )
        return result

    def select(self, method):
        registered = [c for c in self.registry if c["method"] == method]
        paths = [
            self.output / method / f"configurations/{c['id']}.json" for c in registered
        ]
        if not all(p.exists() for p in paths):
            raise ValueError(
                f"{method} is incomplete; all registered configurations are required for selection"
            )
        results = [self.evaluate(cfg) for cfg in registered]
        if any(
            r["status"] != "fully_evaluated" or r["run_key"] != self.run_key
            for r in results
        ):
            raise ValueError("Invalid selection evidence")
        # One maximum-mean rule; exact ties resolve once in preregistered order.
        winner = max(results, key=lambda r: r["mean_cv_f1"])
        selection = dict(
            method=method,
            config=winner["config"],
            run_key=self.run_key,
            evidence={str(p.relative_to(self.output)): sha256(p) for p in paths},
            mean_cv_f1=winner["mean_cv_f1"],
            baseline_cv_f1=self.references["qwen_hybrid"]["record"]["mean_cv_f1"],
            interpretation="selection diagnostic; no independent improvement claim",
        )
        path = self.output / method / "selected_config.json"
        if path.exists():
            stored = read_signed(path)
            if any(stored[k] != v for k, v in selection.items()):
                raise ValueError("Frozen selection changed")
            return stored
        return signed_record(path, dict(selection, frozen_at_utc=utc_now()))

    def export(self, method, *, expected_rows=1000):
        selection = self.select(
            method
        )  # freeze before reading test inputs for inference
        cfg = selection["config"]
        test_path = Path(self.config["test_path"])
        if sha256(test_path) != self.manifest["test_sha256"]:
            raise ValueError("Test fingerprint changed")
        test = load_test(test_path)
        texts = test["Input Data"].tolist()
        archive = self.output / f"{method}_submission.zip"
        record_path = self.output / method / "submission_verification.json"
        if archive.exists():
            record = read_signed(record_path)
            verified = validate_submission(archive, texts, expected_rows=expected_rows)
            if verified != record["validation"] or record["selection_sha256"] != sha256(
                self.output / method / "selected_config.json"
            ):
                raise ValueError("Existing export context changed")
            return record
        started = utc_now()
        tick = time.perf_counter()
        # Namespace test IDs after original training IDs; no real group can collide.
        query_ids = np.arange(len(texts)) + len(self.all_y)
        pred, scores, neighbors, generations = self.predict_partition(
            cfg,
            fit_ids=np.arange(len(self.all_y)),
            fit_groups=self.all_groups,
            fit_texts=self.all_texts,
            fit_y=self.all_y,
            query_ids=query_ids,
            query_groups=[None] * len(texts),
            query_texts=texts,
        )
        if len(texts) != expected_rows:
            raise ValueError("Test row count changed")
        prediction_frame(
            np.arange(len(texts)),
            texts,
            pred,
            config=cfg["id"],
            revision=self.model_revisions(cfg),
            scores=scores,
        ).to_csv(self.output / method / "test_predictions.csv", index=False)
        write_json(
            self.output / method / "test_inference.json",
            dict(
                started_at_utc=started,
                completed_at_utc=utc_now(),
                runtime_seconds=time.perf_counter() - tick,
                query_id_namespace="test cache IDs = original test row + train row count",
                neighbors=neighbors,
                generation_keys=[r["key"] for r in generations],
                selection_sha256=sha256(self.output / method / "selected_config.json"),
            ),
        )
        # The existing validator reopens and checks the one-member ZIP and every raw string.
        verified = export_submission(archive, texts, pred, expected_rows=expected_rows)
        shutil.copyfile(archive, self.output / method / "submission.zip")
        return signed_record(
            record_path,
            dict(
                status="valid_experimental_candidate",
                validation=verified,
                selection_sha256=sha256(self.output / method / "selected_config.json"),
                hidden_test_score=None,
            ),
        )
