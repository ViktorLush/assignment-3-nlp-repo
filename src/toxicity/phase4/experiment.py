"""Phase 4 data, predictions, selection and export.

One object owns the frozen 799-row folds and the fifteen candidates.
Model weights load only when a prediction needs them, and the generator is
released before the encoder so both are not resident together.
"""

import json
import shutil
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..data import CULTURES, binary_matrix, load_test, load_train, sha256
from ..embeddings import encode_qwen
from ..export import export_submission, validate_submission
from ..linear import fit_linear
from ..metrics import evaluate
from ..phase2_core import grouped_folds, validate_folds
from ..utils import fingerprint, read_json, write_json
from .generation import HuggingFaceGenerator, JsonEngine, generation_spec
from .prompts import FRAMES, NORMS, classification_prompt, representation_prompt
from .protocol import (
    CLASSIFIER,
    ENCODER,
    GENERATOR,
    TEST_SHA,
    TRAIN_SHA,
    method_configs,
)
from .retrieval import RetrievalIndex, unit_vectors, vote

SMOKE_TEXTS = (
    "Thank you for the invitation.",
    "People who behave that way are worthless.",
)
PROTECTED = (
    "data",
    "artifacts/phase1",
    "artifacts/phase2",
    "artifacts/phase3",
    "artifacts/submissions",
    "artifacts/archive",
    "artifacts/phase4/reliability_audit",
    "artifacts/phase4/qwen35_update",
)


@dataclass(frozen=True)
class Settings:
    root: Path
    output: Path
    checkpoint_cache: Path
    generation_batch_size: int = 1
    embedding_batch_size: int = 8
    representation_batch_size: int = 2
    max_input_tokens: int = 4096
    max_new_tokens: int = 512
    max_attempts: int = 2

    def identity(self):
        from .prompts import prompt_spec

        return fingerprint(
            dict(
                encoder=ENCODER,
                generator=GENERATOR,
                prompts=prompt_spec(),
                classifier=CLASSIFIER,
                candidates=method_configs(),
                max_input_tokens=self.max_input_tokens,
                max_new_tokens=self.max_new_tokens,
                max_attempts=self.max_attempts,
                generation_batch_size=self.generation_batch_size,
                embedding_batch_size=self.embedding_batch_size,
                representation_batch_size=self.representation_batch_size,
                original_max_length=128,
                representation_max_length=1024,
            )
        )


def verify_dataset(root, train_path, test_path):
    """Check official files and the frozen split. Does not load a model."""
    root, train_path, test_path = Path(root), Path(train_path), Path(test_path)
    for path in (train_path, test_path, root / "artifacts/phase1/split.json", root / "artifacts/phase3/cv_splits.npz"):
        if not path.exists():
            raise FileNotFoundError(f"Required file is missing: {path}")
    if sha256(train_path) != TRAIN_SHA:
        raise ValueError(f"Training file is not the official train.csv (sha256 {sha256(train_path)}).")
    if sha256(test_path) != TEST_SHA:
        raise ValueError(f"Test file is not the official test.csv (sha256 {sha256(test_path)}).")
    frame, labels = load_train(train_path)
    test = load_test(test_path)
    if len(frame) != 1000 or len(test) != 1000:
        raise ValueError("Expected 1000 training rows and 1000 test rows.")
    if set(test["Input Data"]) & set(frame["Input Data"]):
        raise ValueError("Train and test texts overlap.")
    split = read_json(root / "artifacts/phase1/split.json")
    groups = np.asarray(split["group_ids"])
    fitting = np.asarray(split["fitting_indices"], dtype=int)
    holdout = np.asarray(split["validation_indices"], dtype=int)
    if groups.shape != (1000,) or len(fitting) != 799 or len(holdout) != 201:
        raise ValueError("Phase 1 split is not the frozen 799/201 partition.")
    if set(fitting.tolist()) & set(holdout.tolist()):
        raise ValueError("Phase 1 fitting and holdout groups of rows overlap.")
    if set(fitting.tolist()) | set(holdout.tolist()) != set(range(1000)):
        raise ValueError("Phase 1 split does not cover every training row once.")
    with np.load(root / "artifacts/phase3/cv_splits.npz") as stored:
        ids = stored["row_ids"].copy()
        folds = stored["fold_ids"].copy()
        cv_groups = stored["group_ids"].copy()
        truth = stored["y_true"].copy()
    if set(ids.tolist()) != set(fitting.tolist()):
        raise ValueError("Phase 3 CV rows are not the Phase 1 fitting partition.")
    if not np.array_equal(truth, labels[ids]) or not np.array_equal(cv_groups, groups[ids]):
        raise ValueError("CV labels or near-duplicate groups do not match the training table.")
    validate_folds(truth, cv_groups, folds)
    return dict(
        texts=frame["Input Data"].to_numpy(),
        labels=labels,
        groups=groups,
        ids=ids,
        folds=folds,
        test_texts=test["Input Data"].to_numpy(),
        test_path=test_path,
    )


def assert_output_safe(root, output, train_path, test_path):
    output = Path(output).resolve()
    root = Path(root).resolve()
    if output == root or output == root / "artifacts" or output == root / "artifacts/phase4":
        raise ValueError("Choose a dedicated output directory, for example artifacts/phase4/run.")
    protected = [root / relative for relative in PROTECTED]
    if any(output == path or output.is_relative_to(path) for path in protected):
        raise ValueError("Output would overwrite completed research evidence or source data.")
    for source in (train_path, test_path):
        if Path(source).resolve().is_relative_to(output):
            raise ValueError("Output must not contain the datasets.")


def read_predictions(path, ids, folds, groups, labels):
    try:
        with np.load(path, allow_pickle=False) as stored:
            for key, expected in (
                ("row_ids", ids),
                ("fold_ids", folds),
                ("group_ids", groups),
                ("y_true", labels),
            ):
                if not np.array_equal(stored[key], expected):
                    raise ValueError(f"OOF alignment mismatch: {key}")
            predicted = binary_matrix(stored["predictions"], rows=len(ids))
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"OOF artifact changed: {path}") from exc
    return predicted


def _ids(values):
    return [int(value) for value in np.asarray(values).tolist()]


def _demo_representation(kind):
    schema = NORMS if kind == "norms" else FRAMES
    result = {key: [] if typ is list else "observed: context unavailable" for key, typ in schema.items()}
    if kind == "norms":
        result["relevant_social_dimensions"] = ["inferred: respect"]
        result["potential_norm_conflicts"] = ["inferred: uncertain"]
    else:
        result["descriptive_categories"] = ["ambiguous", "benign"]
    return result


class _MockGenerator:
    """Deterministic stand-in used by --mock. It never loads weights."""

    last_stats = {}
    loading_info = {}

    def __call__(self, batch):
        outputs = []
        for messages in batch:
            system = messages[0]["content"]
            if "Required schema:" in system:
                kind = "norms" if '"social_situation"' in system else "frames"
                outputs.append(json.dumps(_demo_representation(kind)))
            else:
                outputs.append(json.dumps(dict(zip(CULTURES, [0, 1, 0, 1, 0]))))
        return outputs

    def close(self):
        return None


def _fake_embeddings(texts, ids, tag, *, representation=False):
    del ids, tag, representation
    rows = []
    for text in texts:
        seed = int(fingerprint(str(text))[:8], 16)
        rows.append(np.random.default_rng(seed).normal(size=8))
    return unit_vectors(np.asarray(rows, dtype=float))


def _overlap(fit_ids, query_ids, fit_groups, query_groups):
    if set(_ids(fit_ids)) & set(_ids(query_ids)):
        return True
    query = {int(group) for group in query_groups if group is not None}
    return bool(set(_ids(fit_groups)) & query)


class Experiment:
    def __init__(
        self,
        settings,
        *,
        texts,
        labels,
        groups,
        ids,
        folds,
        test_texts,
        test_path=None,
        official=False,
        encode=None,
        generator=None,
    ):
        self.settings = settings
        self.root = Path(settings.root)
        self.output = Path(settings.output)
        self.official = official
        self.test_path = None if test_path is None else Path(test_path)
        self.all_texts = np.asarray(texts)
        self.all_y = binary_matrix(labels)
        self.all_groups = np.asarray(groups)
        self.ids = np.asarray(ids, dtype=int)
        self.folds = np.asarray(folds, dtype=int)
        self.groups = self.all_groups[self.ids]
        self.texts = self.all_texts[self.ids]
        self.y = self.all_y[self.ids]
        self.test_texts = np.asarray(test_texts)
        if len(self.ids) != len(self.folds) or len(self.texts) != len(self.ids):
            raise ValueError("CV ids, folds and texts must align.")
        self.identity = settings.identity()
        self._encode_override = encode
        self.generator = generator
        self.prediction_engine = None
        self.label_free = None

    @classmethod
    def from_official(cls, settings, train_path, test_path):
        assert_output_safe(settings.root, settings.output, train_path, test_path)
        data = verify_dataset(settings.root, train_path, test_path)
        return cls(settings, official=True, **data)

    @classmethod
    def demo(cls, settings):
        """Thirty synthetic rows for the mock smoke. Not a scientific result."""
        ids = np.arange(30)
        labels = (ids[:, None] + np.arange(5)) % 2
        return cls(
            settings,
            texts=np.array([f"Synthetic example number {i}, with a distinct phrase." for i in ids]),
            labels=labels,
            groups=ids // 2,
            ids=ids,
            folds=(ids // 2) % 5,
            test_texts=np.array(["Synthetic smoke one.", "Synthetic smoke two."]),
            official=False,
        )

    def ensure_output(self):
        train = self.root / "data/public_data/train.csv"
        test = self.test_path or (self.root / "data/test.csv")
        assert_output_safe(self.root, self.output, train, test)
        self.output.mkdir(parents=True, exist_ok=True)
        path = self.output / "run.json"
        payload = dict(
            identity=self.identity,
            encoder=ENCODER,
            generator=GENERATOR,
            candidates=method_configs(),
            max_input_tokens=self.settings.max_input_tokens,
            max_new_tokens=self.settings.max_new_tokens,
            max_attempts=self.settings.max_attempts,
            generation_batch_size=self.settings.generation_batch_size,
            embedding_batch_size=self.settings.embedding_batch_size,
            representation_batch_size=self.settings.representation_batch_size,
        )
        if path.exists():
            saved = read_json(path)
            if saved.get("identity") != self.identity:
                raise ValueError(
                    "This output directory belongs to a different Phase 4 study. "
                    "Choose a new --output. Existing files were not modified."
                )
            return
        write_json(path, payload)

    def _generator_config(self):
        return dict(
            generator=GENERATOR,
            max_input_tokens=self.settings.max_input_tokens,
            max_new_tokens=self.settings.max_new_tokens,
            max_attempts=self.settings.max_attempts,
            generation_batch_size=self.settings.generation_batch_size,
        )

    def _engines(self):
        if self.prediction_engine is None:
            if self.generator is None:
                self.generator = HuggingFaceGenerator(
                    self._generator_config(), self.settings.checkpoint_cache
                )
            spec = generation_spec(self._generator_config())
            cache = self.output / "cache"
            self.prediction_engine = JsonEngine(
                self.generator,
                spec,
                cache / "predictions",
                batch_size=self.settings.generation_batch_size,
                resume=True,
            )
            self.label_free = JsonEngine(
                self.generator,
                spec,
                cache / "label_free",
                batch_size=self.settings.generation_batch_size,
                resume=True,
            )
        return self.prediction_engine, self.label_free

    def encode(self, texts, ids, tag, *, representation=False):
        if self.generator is not None:
            self.generator.close()
        if self._encode_override is not None:
            return self._encode_override(texts, ids, tag, representation=representation)
        spec = dict(
            max_length=1024 if representation else 128,
            batch_size=(
                self.settings.representation_batch_size
                if representation
                else self.settings.embedding_batch_size
            ),
        )
        return encode_qwen(
            list(texts),
            np.asarray(ids, dtype=int),
            checkpoint=ENCODER,
            spec=spec,
            cache_dir=self.output / "embeddings",
            checkpoint_cache=self.settings.checkpoint_cache,
            tag=tag,
        )

    def _encode_aligned(self, texts, ids, tag, *, representation=False):
        ids = np.asarray(ids, dtype=int)
        texts = list(texts)
        order = np.argsort(ids, kind="mergesort")
        encoded = self.encode(
            [texts[i] for i in order],
            ids[order],
            tag,
            representation=representation,
        )
        return encoded[np.argsort(order, kind="mergesort")]

    def representations(self, texts, ids, kind, *, context):
        engine, label_free = self._engines()
        del engine
        records = label_free.run(
            [
                dict(row_id=int(row_id), messages=representation_prompt(text, kind))
                for row_id, text in zip(ids, texts)
            ],
            kind,
            context,
        )
        return [record["parsed"] for record in records]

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
        fit_ids, query_ids = np.asarray(fit_ids, dtype=int), np.asarray(query_ids, dtype=int)
        fit_y = binary_matrix(fit_y)
        if _overlap(fit_ids, query_ids, fit_groups, query_groups):
            raise ValueError("Fitting/query partition or near-duplicate group overlap")
        kind = cfg["kind"]
        if kind in ("representation", "combined"):
            rep_kind = cfg["representation"]
            all_ids = np.r_[fit_ids, query_ids]
            reps = self.representations(
                list(fit_texts) + list(query_texts),
                all_ids,
                rep_kind,
                context={"scope": "label_free", "kind": rep_kind},
            )
            encoded = self._encode_aligned(
                [json.dumps(rep, sort_keys=True, ensure_ascii=False) for rep in reps],
                all_ids,
                rep_kind,
                representation=True,
            )
            features_fit, features_query = encoded[: len(fit_ids)], encoded[len(fit_ids) :]
            if kind == "combined":
                original = self._encode_aligned(
                    list(fit_texts) + list(query_texts), all_ids, "original"
                )
                features_fit = np.c_[
                    unit_vectors(original[: len(fit_ids)]), unit_vectors(features_fit)
                ]
                features_query = np.c_[
                    unit_vectors(original[len(fit_ids) :]), unit_vectors(features_query)
                ]
            _, scores, _ = fit_linear(
                "semantic",
                cfg["C"],
                1,
                fit_texts,
                fit_y,
                query_texts,
                features_fit,
                features_query,
            )
            return (scores >= CLASSIFIER["threshold"]).astype(int), scores, []

        neighbors = [[] for _ in query_ids]
        if kind != "zero":
            all_ids = np.r_[fit_ids, query_ids]
            encoded = self._encode_aligned(
                list(fit_texts) + list(query_texts), all_ids, "original"
            )
            lookup = dict(zip(all_ids.tolist(), encoded))
            index = RetrievalIndex(
                fit_ids,
                fit_groups,
                fit_texts,
                fit_y,
                np.array([lookup[int(row_id)] for row_id in fit_ids]),
            )
            neighbors = [
                index.query(
                    int(row_id),
                    None if group is None else int(group),
                    lookup[int(row_id)],
                    cfg["k"],
                    random=kind == "random",
                )
                for row_id, group in zip(query_ids, query_groups)
            ]
        if kind in ("uniform", "weighted"):
            scores = np.array([vote(rows, kind == "weighted") for rows in neighbors])
            return (scores >= CLASSIFIER["threshold"]).astype(int), scores, neighbors
        auxiliary = None
        if kind == "reasoned":
            auxiliary = self.representations(
                query_texts,
                query_ids,
                cfg["representation"],
                context={"scope": "label_free", "kind": cfg["representation"]},
            )
        engine, _ = self._engines()
        records = engine.run(
            [
                dict(
                    row_id=int(row_id),
                    messages=classification_prompt(
                        text,
                        rows,
                        None if auxiliary is None else auxiliary[position],
                    ),
                )
                for position, (row_id, text, rows) in enumerate(
                    zip(query_ids, query_texts, neighbors)
                )
            ],
            "labels",
            {
                "config_id": cfg["id"],
                "fit_ids": _ids(fit_ids),
                "fit_labels": fit_y.tolist(),
            },
        )
        return binary_matrix([record["parsed"] for record in records]), None, neighbors

    def _fold_path(self, cfg, fold):
        return self.output / cfg["method"] / "folds" / cfg["id"] / f"{fold}.json"

    def evaluate(self, cfg, folds=None):
        self.ensure_output()
        if cfg not in method_configs():
            raise ValueError(f"{cfg.get('id')} is not one of the fifteen configurations")
        requested = list(range(5) if folds is None else folds)
        records = []
        for fold in requested:
            fit = np.flatnonzero(self.folds != fold)
            val = np.flatnonzero(self.folds == fold)
            key = fingerprint(
                dict(
                    identity=self.identity,
                    config=cfg,
                    fold=int(fold),
                    fit=_ids(self.ids[fit]),
                    val=_ids(self.ids[val]),
                )
            )
            path = self._fold_path(cfg, fold)
            if path.exists():
                cached = read_json(path)
                if cached.get("key") != key:
                    raise ValueError(f"Saved fold does not match this study: {path}")
                if cached.get("status") == "completed":
                    if cached["row_ids"] != _ids(self.ids[val]):
                        raise ValueError(f"Saved fold rows changed: {path}")
                    binary_matrix(cached["predictions"], rows=len(val))
                    records.append(cached)
                    continue
            started = time.perf_counter()
            print(f"{cfg['id']} fold {fold}: running", flush=True)
            try:
                predicted, scores, neighbors = self.predict_partition(
                    cfg,
                    fit_ids=self.ids[fit],
                    fit_groups=self.groups[fit],
                    fit_texts=self.texts[fit],
                    fit_y=self.y[fit],
                    query_ids=self.ids[val],
                    query_groups=self.groups[val],
                    query_texts=self.texts[val],
                )
            except Exception as exc:
                path.parent.mkdir(parents=True, exist_ok=True)
                write_json(
                    path,
                    dict(
                        status="failed",
                        key=key,
                        config_id=cfg["id"],
                        fold=int(fold),
                        error=f"{type(exc).__name__}: {exc}",
                        traceback=traceback.format_exc(),
                    ),
                )
                raise
            metric = evaluate(self.y[val], predicted)
            record = dict(
                status="completed",
                key=key,
                config_id=cfg["id"],
                fold=int(fold),
                row_ids=_ids(self.ids[val]),
                predictions=predicted.astype(int).tolist(),
                scores=None if scores is None else np.asarray(scores).tolist(),
                neighbors=[
                    [
                        dict(
                            row_id=int(item["row_id"]),
                            group_id=int(item["group_id"]),
                            similarity=float(item["similarity"]),
                            labels=[int(value) for value in item["labels"]],
                        )
                        for item in rows
                    ]
                    for rows in neighbors
                ],
                validation=metric,
                runtime_seconds=time.perf_counter() - started,
            )
            write_json(path, record)
            records.append(read_json(path))
            print(f"{cfg['id']} fold {fold}: macro-F1 {metric['macro_f1']:.4f}", flush=True)
        if requested != list(range(5)):
            return dict(
                config_id=cfg["id"],
                status="incomplete",
                folds_completed=len(records),
            )
        return self._collect(cfg, records)

    def _collect(self, cfg, records):
        predicted = np.full(self.y.shape, -1, dtype=int)
        scores = np.full(self.y.shape, np.nan)
        for record in records:
            mask = self.folds == record["fold"]
            predicted[mask] = record["predictions"]
            if record["scores"] is not None:
                scores[mask] = record["scores"]
        binary_matrix(predicted, rows=len(self.ids))
        path = self.output / cfg["method"] / "predictions" / f"{cfg['id']}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        reusable = False
        if path.exists():
            try:
                reusable = np.array_equal(
                    read_predictions(path, self.ids, self.folds, self.groups, self.y),
                    predicted,
                )
            except ValueError:
                reusable = False
        if not reusable:
            payload = dict(
                row_ids=self.ids,
                fold_ids=self.folds,
                group_ids=self.groups,
                y_true=self.y,
                predictions=predicted,
                config_id=np.array(cfg["id"]),
            )
            if np.isfinite(scores).all():
                payload["scores"] = scores
            np.savez_compressed(path, **payload)
        means = [record["validation"]["macro_f1"] for record in records]
        result = dict(
            config=cfg,
            config_id=cfg["id"],
            method=cfg["method"],
            status="fully_evaluated",
            identity=self.identity,
            mean_cv_f1=float(np.mean(means)),
            std_cv_f1=float(np.std(means, ddof=1)),
            per_culture={
                culture: float(
                    np.mean([record["validation"]["per_culture"][culture] for record in records])
                )
                for culture in evaluate(self.y, predicted)["per_culture"]
            },
            pooled_oof=evaluate(self.y, predicted),
            runtime_seconds=float(sum(record["runtime_seconds"] for record in records)),
            has_scores=bool(np.isfinite(scores).all()),
            predictions_sha256=sha256(path),
        )
        destination = self.output / cfg["method"] / "configurations" / f"{cfg['id']}.json"
        write_json(destination, result)
        return read_json(destination)

    def select(self, method):
        self.ensure_output()
        registered = method_configs(method)
        missing = [
            cfg["id"]
            for cfg in registered
            if not (self.output / method / "configurations" / f"{cfg['id']}.json").exists()
        ]
        if missing:
            raise ValueError(f"{method} is incomplete; missing {', '.join(missing)}")
        ranked = []
        for cfg in registered:
            result = read_json(self.output / method / "configurations" / f"{cfg['id']}.json")
            if result.get("status") != "fully_evaluated" or result.get("identity") != self.identity:
                raise ValueError(f"Invalid selection evidence for {cfg['id']}")
            prediction_path = self.output / method / "predictions" / f"{cfg['id']}.npz"
            if sha256(prediction_path) != result.get("predictions_sha256"):
                raise ValueError(f"OOF artifact changed: {prediction_path}")
            read_predictions(
                prediction_path,
                self.ids,
                self.folds,
                self.groups,
                self.y,
            )
            ranked.append(result)
        winner = ranked[0]
        for result in ranked[1:]:
            if result["mean_cv_f1"] > winner["mean_cv_f1"]:
                winner = result
        selection = dict(
            method=method,
            config=winner["config"],
            config_id=winner["config_id"],
            mean_cv_f1=winner["mean_cv_f1"],
            identity=self.identity,
            role="grouped-CV selection score; not an independent estimate",
        )
        path = self.output / method / "selected_config.json"
        if path.exists():
            stored = read_json(path)
            if stored.get("config_id") != selection["config_id"] or stored.get("identity") != self.identity:
                raise ValueError("Frozen selection changed. Existing selection was not overwritten.")
            return stored
        write_json(path, selection)
        print(
            f"{method}: selected {selection['config_id']} "
            f"(mean fold macro-F1 {selection['mean_cv_f1']:.4f})",
            flush=True,
        )
        return read_json(path)

    def export(self, method):
        selection = self.select(method)
        texts = list(self.test_texts)
        if self.official:
            if self.test_path is None or sha256(self.test_path) != TEST_SHA:
                raise ValueError("Official test file changed.")
            reloaded = load_test(self.test_path)["Input Data"].tolist()
            if reloaded != texts or len(texts) != 1000:
                raise ValueError("Official test sequence changed.")
        archive = self.output / f"{method}_submission.zip"
        record_path = self.output / method / "submission_verification.json"
        if archive.exists() and record_path.exists():
            stored = read_json(record_path)
            verified = validate_submission(archive, texts, expected_rows=len(texts))
            if stored.get("validation") != verified or stored.get("config_id") != selection["config_id"]:
                raise ValueError("Existing submission does not match the frozen selection.")
            return stored
        query_ids = np.arange(len(texts)) + len(self.all_y)
        predicted, _, _ = self.predict_partition(
            selection["config"],
            fit_ids=np.arange(len(self.all_y)),
            fit_groups=self.all_groups,
            fit_texts=self.all_texts,
            fit_y=self.all_y,
            query_ids=query_ids,
            query_groups=[None] * len(texts),
            query_texts=texts,
        )
        verified = export_submission(archive, texts, predicted, expected_rows=len(texts))
        record = dict(
            status="experimental_candidate",
            method=method,
            config_id=selection["config_id"],
            validation=verified,
            note="Candidate export. It does not replace artifacts/submission_best.zip.",
        )
        write_json(record_path, record)
        print(f"wrote {archive}", flush=True)
        return read_json(record_path)

    def smoke(self, *, mock=False):
        self.ensure_output()
        path = self.output / "smoke.json"
        if mock and any(self.output.glob("*/predictions/*.npz")):
            raise RuntimeError("Refusing a mock smoke in a directory that already has predictions.")
        if path.exists():
            saved = read_json(path)
            if mock and saved.get("device") not in (None, "mock"):
                raise RuntimeError("Refusing to replace a CUDA smoke record with a mock.")
            same = saved.get("status") == "passed" and saved.get("identity") == self.identity
            if same and saved.get("device") == "mock" and not mock:
                raise RuntimeError(
                    "This directory recorded a mock smoke. Choose a new --output and run smoke on CUDA."
                )
            if same and not mock and saved.get("device") != "mock":
                print("smoke already passed", flush=True)
                return saved
            if same and mock and saved.get("device") == "mock":
                print("mock smoke already passed", flush=True)
                return saved
        if mock:
            if self.generator is None:
                self.generator = _MockGenerator()
            if self._encode_override is None:
                self._encode_override = _fake_embeddings
        ids = np.array([10_000_000, 10_000_001])
        try:
            representations = self.representations(
                SMOKE_TEXTS,
                ids,
                "norms",
                context={"scope": "smoke", "kind": "norms"},
            )
            engine, _ = self._engines()
            labels = engine.run(
                [
                    dict(row_id=int(row_id), messages=classification_prompt(text))
                    for row_id, text in zip(ids, SMOKE_TEXTS)
                ],
                "labels",
                {"scope": "smoke"},
            )
            vectors = self.encode(SMOKE_TEXTS, ids, "smoke-original")
            if vectors.shape[0] != 2 or not np.isfinite(vectors).all():
                raise ValueError("Smoke embeddings are missing or nonfinite.")
            stats = getattr(self.generator, "last_stats", {})
            loading = getattr(self.generator, "loading_info", {})
            payload = dict(
                status="passed",
                identity=self.identity,
                device="mock" if mock else "cuda",
                parsed_labels=[record["parsed"] for record in labels],
                representation_keys=sorted(representations[0]),
                embedding_shape=list(vectors.shape),
                model_class=loading.get("model_class"),
                parameter_dtype=loading.get("parameter_dtype"),
                eos_token_ids=loading.get("eos_token_ids"),
                cuda_peak_allocated_bytes=stats.get("cuda_peak_allocated_bytes"),
                cuda_peak_reserved_bytes=stats.get("cuda_peak_reserved_bytes"),
            )
        except Exception as exc:
            write_json(
                path,
                dict(
                    status="failed",
                    identity=self.identity,
                    device="mock" if mock else "cuda",
                    error=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc(),
                ),
            )
            raise
        finally:
            if self.generator is not None:
                self.generator.close()
        write_json(path, payload)
        return payload

    def assert_real_smoke(self):
        path = self.output / "smoke.json"
        if not path.exists():
            raise RuntimeError(
                "No smoke.json in the output directory. Run `python -m toxicity.phase4 smoke` "
                "and read it before a corpus run."
            )
        saved = read_json(path)
        if saved.get("status") != "passed" or saved.get("identity") != self.identity:
            raise RuntimeError(
                f"Smoke did not pass for this study ({saved.get('error', saved.get('status'))})."
            )
        if saved.get("device") == "mock":
            raise RuntimeError(
                "Mock smoke cannot authorize corpus inference. Use a new --output and run smoke on CUDA."
            )

    def nested_knn(self):
        """Outer estimate of choosing among the six kNN configurations only."""
        self.ensure_output()
        path = self.output / "retrieval" / "nested_knn" / "result.json"
        prediction_path = path.with_suffix(".npz")
        if path.exists() and prediction_path.exists():
            saved = read_json(path)
            if saved.get("identity") != self.identity:
                raise ValueError("Nested kNN cache belongs to a different study.")
            read_predictions(prediction_path, self.ids, self.folds, self.groups, self.y)
            return saved
        embeddings = self.encode(self.texts, self.ids, "original")
        choices = [cfg for cfg in method_configs("retrieval") if cfg["kind"] in ("uniform", "weighted")]
        predicted = np.full(self.y.shape, -1, dtype=int)
        records = []

        def predict(cfg, fit, val):
            index = RetrievalIndex(
                self.ids[fit],
                self.groups[fit],
                self.texts[fit],
                self.y[fit],
                embeddings[fit],
            )
            return np.array(
                [
                    (
                        vote(
                            index.query(int(self.ids[row]), int(self.groups[row]), embeddings[row], cfg["k"]),
                            cfg["kind"] == "weighted",
                        )
                        >= CLASSIFIER["threshold"]
                    ).astype(int)
                    for row in val
                ]
            )

        for fold in range(5):
            fit = np.flatnonzero(self.folds != fold)
            val = np.flatnonzero(self.folds == fold)
            inner = grouped_folds(self.y[fit], self.groups[fit], n_splits=4)
            means = []
            for cfg in choices:
                means.append(
                    float(
                        np.mean(
                            [
                                evaluate(
                                    self.y[fit[inner == inner_fold]],
                                    predict(cfg, fit[inner != inner_fold], fit[inner == inner_fold]),
                                )["macro_f1"]
                                for inner_fold in range(4)
                            ]
                        )
                    )
                )
            chosen = choices[int(np.argmax(means))]
            predicted[val] = predict(chosen, fit, val)
            records.append(
                dict(
                    fold=int(fold),
                    selected=chosen["id"],
                    validation=evaluate(self.y[val], predicted[val]),
                )
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            prediction_path,
            row_ids=self.ids,
            fold_ids=self.folds,
            group_ids=self.groups,
            y_true=self.y,
            predictions=predicted,
        )
        result = dict(
            status="fully_evaluated",
            identity=self.identity,
            folds=records,
            mean_outer_f1=float(np.mean([record["validation"]["macro_f1"] for record in records])),
            scope="Six kNN configurations only. This does not choose among generative or representation methods.",
        )
        write_json(path, result)
        return read_json(path)

    def run(self, *, methods, config_ids=None, folds=None, nested_knn=False):
        if self.official:
            self.assert_real_smoke()
        self.ensure_output()
        for method in methods:
            for cfg in method_configs(method, config_ids):
                self.evaluate(cfg, folds)
            complete = folds is None and config_ids is None
            if complete:
                self.select(method)
                self.export(method)
        if nested_knn:
            self.nested_knn()


def bundle(output):
    output = Path(output)
    if not output.exists():
        raise FileNotFoundError(f"Nothing to bundle at {output}")
    destination = output.parent / f"{output.name}_bundle.zip"
    base = destination.with_suffix("")
    archive = Path(shutil.make_archive(str(base), "zip", root_dir=output))
    if archive != destination:
        archive.replace(destination)
    return destination
