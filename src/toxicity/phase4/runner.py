"""Explicit Kaggle stages. Full runs are blocked outside Kaggle CUDA sessions."""

import argparse
import logging
import os
import platform
import shutil
import sys
import time
import traceback
from importlib.metadata import distributions
from pathlib import Path

from .configuration import contract

_ENVIRONMENT = contract()[2]
os.environ.setdefault(
    "CUBLAS_WORKSPACE_CONFIG", _ENVIRONMENT["cublas_workspace_config"]
)
os.environ.setdefault("USE_HUB_KERNELS", _ENVIRONMENT["use_hub_kernels"])

import numpy as np

from ..data import load_test, sha256
from ..metrics import evaluate
from ..phase2_core import grouped_folds
from ..runtime import configure_logging
from ..utils import read_json, utc_now, write_json
from .analysis import bundle, report
from .dependencies import preflight
from .generation import JsonEngine, generation_diagnostics
from .prompts import classification_prompt, prompt_spec, representation_prompt
from .protocol import CLASSIFIER, METHODS
from .retrieval import RetrievalIndex, vote
from .study import Study, aligned_predictions, signed_record

LOGGER = logging.getLogger(__name__)


def require_kaggle():
    import torch

    if not Path("/kaggle/working").is_dir() or not torch.cuda.is_available():
        raise RuntimeError(
            "Expensive Phase 4 stages are allowed only on Kaggle with CUDA. Use local mocks/tests."
        )


def hardware():
    import psutil
    import torch

    return dict(
        python=sys.version,
        platform=platform.platform(),
        at_utc=utc_now(),
        ram_bytes=psutil.virtual_memory().total,
        free_disk_bytes=psutil.disk_usage(".").free,
        torch=torch.__version__,
        cuda_runtime=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        cuda_compiled_architectures=torch.cuda.get_arch_list()
        if torch.cuda.is_available()
        else [],
        gpus=[
            dict(
                name=torch.cuda.get_device_name(i),
                memory_bytes=torch.cuda.get_device_properties(i).total_memory,
                capability=list(torch.cuda.get_device_capability(i)),
            )
            for i in range(torch.cuda.device_count())
        ],
        nondeterminism="Greedy decoding, fixed seed42 and deterministic algorithms requested with warnings. GPU/kernel/version changes can affect floating point outputs.",
    )


def prepare(study):
    test_path = Path(study.config["test_path"])
    if sha256(test_path) != study.manifest["test_sha256"]:
        raise ValueError("Test fingerprint changed")
    test = load_test(test_path)
    if len(test) != 1000 or set(test["Input Data"]) & set(study.all_texts):
        raise ValueError("Test integrity mismatch")
    env_path = study.output / "environment.json"
    if not env_path.exists():
        write_json(env_path, hardware())
        packages = sorted(
            {
                f"{d.metadata['Name']}=={d.version}"
                for d in distributions()
                if d.metadata["Name"]
            }
        )
        (study.output / "dependencies.txt").write_text("\n".join(packages) + "\n")
    else:
        latest = hardware()
        prior = read_json(env_path)
        if any(
            latest[k] != prior[k] for k in ("gpus", "python", "cuda_runtime", "torch")
        ):
            raise ValueError(
                "Python/CUDA/GPU environment changed; use a new output directory to avoid mixing numerical settings"
            )
    for method in METHODS:
        write_json(study.output / method / "prompts/spec.json", prompt_spec())
        write_json(
            study.output / method / "protocol.json",
            dict(
                manifest=study.manifest,
                run_key=study.run_key,
                metric="Mean binary class-macro F1 across the five targets, labels=[0,1], zero_division=0",
            ),
        )
        write_json(
            study.output / method / "configurations/registry.json",
            [c for c in study.registry if c["method"] == method],
        )
    source_review = study.root / study.manifest.get(
        "source_review_path", "artifacts/phase4/source_review.json"
    )
    if source_review.resolve() != (study.output / "source_review.json").resolve():
        shutil.copyfile(source_review, study.output / "source_review.json")
    write_json(
        study.output / "data_validation.json",
        dict(
            train_sha256=sha256(study.train_path),
            test_sha256=sha256(test_path),
            test_rows=len(test),
            cultures=list(study.manifest["cultures"]),
            labeled_rows=len(study.all_y),
            cv_rows=len(study.ids),
            cv_fold_sizes=[int((study.folds == f).sum()) for f in range(5)],
            group_isolation=True,
            holdout="201 previously inspected rows excluded from Phase 4 CV",
        ),
    )


def gpu_smoke(study):
    require_kaggle()
    existing = study.output / "gpu_smoke.json"
    if existing.exists():
        from .study import read_signed

        prior = read_signed(existing)
        if prior["status"] != "completed" or prior["run_key"] != study.run_key:
            raise ValueError("Existing GPU smoke identity differs")
        return prior
    texts = [
        "Thank you for helping with my presentation.",
        "Please let me finish before you respond.",
    ]
    ids = [-2, -1]
    tick = time.perf_counter()
    engine = JsonEngine(
        study.generator,
        study.engine_spec(),
        study.output / "smoke/cache",
        batch_size=study.config["generation_batch_size"],
        resume=True,
    )
    outcomes = {}
    for kind in ("labels", "norms", "frames"):
        requests = [
            dict(
                row_id=i,
                messages=classification_prompt(t)
                if kind == "labels"
                else representation_prompt(t, kind),
            )
            for i, t in zip(ids, texts)
        ]
        records = engine.run(
            requests, kind, context={"scope": "synthetic_gpu_smoke", "kind": kind}
        )
        outcomes[kind] = [r["status"] for r in records]
    embeddings = study.encode(texts, ids, "synthetic-smoke")
    signed_record(
        study.output / "gpu_smoke.json",
        dict(
            status="completed",
            run_key=study.run_key,
            rows=2,
            outputs=outcomes,
            embedding_shape=list(embeddings.shape),
            seconds=time.perf_counter() - tick,
            gpu=hardware()["gpus"],
            cuda_generation=study.generator.last_stats,
            text_model_loading=study.generator.loading_info,
            fp16_t4_status="Verified on this hardware only; inspect GPU name/capability. Other hardware remains unverified.",
            limitation="Two synthetic examples verify orchestration, not corpus JSON reliability or model quality.",
        ),
    )


def nested_knn(study):
    """Cheap restricted nested selection, not an estimate of LLM/architecture selection."""
    from .study import read_signed

    path = study.output / "retrieval/nested_knn/result.json"
    if path.exists():
        result = read_signed(path)
        if result["run_key"] != study.run_key:
            raise ValueError("Nested cache context changed")
        if sha256(path.with_suffix(".npz")) != result["predictions_sha256"]:
            raise ValueError("Nested predictions changed")
        aligned_predictions(
            path.with_suffix(".npz"), study.ids, study.folds, study.groups, study.y
        )
        return result
    embeddings = study.encode(study.texts, study.ids, "original")
    choices = [c for c in study.registry if c["kind"] in ("uniform", "weighted")]
    pred = np.full(study.y.shape, -1)
    records = []
    tick = time.perf_counter()

    def predict(cfg, fit, val):
        index = RetrievalIndex(
            study.ids[fit],
            study.groups[fit],
            study.texts[fit],
            study.y[fit],
            embeddings[fit],
        )
        return np.array(
            [
                (
                    vote(
                        index.query(
                            int(study.ids[j]), study.groups[j], embeddings[j], cfg["k"]
                        ),
                        cfg["kind"] == "weighted",
                    )
                    >= CLASSIFIER["threshold"]
                ).astype(int)
                for j in val
            ]
        )

    for fold in range(5):
        fit, val = (
            np.flatnonzero(study.folds != fold),
            np.flatnonzero(study.folds == fold),
        )
        fold_path = path.parent / f"folds/{fold}.json"
        if fold_path.exists():
            saved = read_signed(fold_path)
            if (
                saved["run_key"] != study.run_key
                or saved["row_ids"] != study.ids[val].tolist()
            ):
                raise ValueError("Nested fold context changed")
            pred[val] = saved["predictions"]
            records.append(saved)
            continue
        fold_start = time.perf_counter()
        inner = grouped_folds(study.y[fit], study.groups[fit], n_splits=4)
        means = []
        for cfg in choices:
            means.append(
                float(
                    np.mean(
                        [
                            evaluate(
                                study.y[fit[inner == f]],
                                predict(cfg, fit[inner != f], fit[inner == f]),
                            )["macro_f1"]
                            for f in range(4)
                        ]
                    )
                )
            )
        chosen = choices[int(np.argmax(means))]
        pred[val] = predict(chosen, fit, val)
        records.append(
            signed_record(
                fold_path,
                dict(
                    fold=fold,
                    run_key=study.run_key,
                    row_ids=study.ids[val].tolist(),
                    predictions=pred[val].tolist(),
                    selected=chosen,
                    inner_means=dict(zip([c["id"] for c in choices], means)),
                    validation=evaluate(study.y[val], pred[val]),
                    runtime_seconds=time.perf_counter() - fold_start,
                ),
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path.with_suffix(".npz"),
        row_ids=study.ids,
        group_ids=study.groups,
        fold_ids=study.folds,
        y_true=study.y,
        predictions=pred,
    )
    return signed_record(
        path,
        dict(
            status="fully_evaluated",
            run_key=study.run_key,
            folds=records,
            mean_outer_f1=float(
                np.mean([r["validation"]["macro_f1"] for r in records])
            ),
            std_outer_f1=float(
                np.std([r["validation"]["macro_f1"] for r in records], ddof=1)
            ),
            runtime_seconds=time.perf_counter() - tick,
            predictions_sha256=sha256(path.with_suffix(".npz")),
            scope="Restricted six-candidate kNN selection only; no unbiased estimate of full Phase 4 selection. Never changes final ordinary-CV ranking.",
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[3]
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=(
            "prepare",
            "smoke",
            *METHODS,
            "finalize",
            "report",
            "bundle",
            "diagnostics",
        ),
        required=True,
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Explicitly authorize expensive work inside Kaggle",
    )
    parser.add_argument("--folds", type=int, nargs="+", choices=range(5))
    parser.add_argument(
        "--configs",
        nargs="+",
        help="Run named registered configurations only; selection still requires the complete method",
    )
    args = parser.parse_args(argv)
    config = read_json(args.config)
    if args.stage in ("diagnostics", "bundle"):
        output = Path(config["output_dir"])
        if not output.is_dir():
            return 0
        if args.stage == "diagnostics":
            generation_diagnostics(output)
        else:
            bundle(output)
        return 0
    expensive = args.stage in (*METHODS, "finalize")
    if expensive:
        if not args.full or config["mode"] != "full":
            raise ValueError(
                "Full execution requires both mode='full' and --full; smoke mode never evaluates/exports official rows"
            )
        require_kaggle()
    # Validate the complete environment before publishing any study files.
    from uuid import uuid4

    failure_dir = Path(config["output_dir"]).parent / "phase4_failures"
    try:
        preflight(args.root)
        study = Study(args.root, config)
    except Exception:
        write_json(
            failure_dir / (args.stage + "-" + uuid4().hex[:12] + ".json"),
            dict(
                stage=args.stage,
                status="failed_before_registration",
                at_utc=utc_now(),
                traceback=traceback.format_exc(),
            ),
        )
        raise
    configure_logging(False)
    marker = study.output / "stages" / (args.stage + ".json")
    start = utc_now()
    signed_record(
        marker,
        dict(
            stage=args.stage,
            status="running",
            started_at_utc=start,
            run_key=study.run_key,
            folds=args.folds,
            configurations=args.configs,
        ),
    )
    try:
        result = execute_stage(study, args, config, expensive)
    except Exception:
        signed_record(
            marker,
            dict(
                stage=args.stage,
                status="failed",
                started_at_utc=start,
                completed_at_utc=utc_now(),
                run_key=study.run_key,
                traceback=traceback.format_exc(),
            ),
        )
        study.generator.close()
        try:
            generation_diagnostics(study.output)
            bundle(study.output)
        except Exception as bundle_error:
            LOGGER.error(
                "Failure evidence remains in %s; bundling failed: %s",
                study.output,
                bundle_error,
            )
        raise
    signed_record(
        marker,
        dict(
            stage=args.stage,
            status="completed" if result == 0 else "incomplete",
            started_at_utc=start,
            completed_at_utc=utc_now(),
            run_key=study.run_key,
            folds=args.folds,
            configurations=args.configs,
        ),
    )
    study.generator.close()
    if args.stage == "smoke" or expensive:
        bundle(study.output)
    return result


def execute_stage(study, args, config, expensive):
    prepare(study)
    if args.stage == "prepare":
        LOGGER.info(
            "Registration, data, folds and prior OOF references verified. No model inference."
        )
    elif args.stage == "smoke":
        try:
            gpu_smoke(study)
        except Exception:
            signed_record(
                study.output / "gpu_smoke_failure.json",
                dict(
                    status="failed",
                    run_key=study.run_key,
                    at_utc=utc_now(),
                    traceback=traceback.format_exc(),
                ),
            )
            raise
        finally:
            generation_diagnostics(study.output)
            bundle(study.output)
        LOGGER.info("GPU smoke completed on two synthetic examples.")
    elif expensive:
        from .study import read_signed

        smoke = read_signed(study.output / "gpu_smoke.json")
        if smoke["status"] != "completed" or smoke["run_key"] != study.run_key:
            raise ValueError(
                "Complete a valid GPU smoke test in this study before full execution"
            )
        failures = []
        if args.stage in METHODS:
            if args.stage not in config["methods"]:
                raise ValueError("Method is disabled in this runtime configuration")
            choices = [c for c in study.registry if c["method"] == args.stage]
            if args.configs and not set(args.configs).issubset(
                {c["id"] for c in choices}
            ):
                raise ValueError("Unknown configuration for selected method")
            for cfg in choices:
                if args.configs and cfg["id"] not in args.configs:
                    continue
                try:
                    study.evaluate(cfg, folds=args.folds)
                except Exception as exc:
                    failures.append(cfg["id"])
                    LOGGER.error(
                        "%s incomplete: %s. See execution.log and generation caches.",
                        cfg["id"],
                        exc,
                    )
                finally:
                    study.generator.close()
            if (
                args.stage == "retrieval"
                and config["nested_knn"]
                and args.folds is None
                and not args.configs
            ):
                nested_knn(study)
        else:
            # Report freezes choices before test inference. Incomplete methods remain explicit.
            report(study)
            for method in config["methods"]:
                try:
                    study.export(method)
                    LOGGER.info(
                        "%s: validated experimental candidate ZIP ready", method
                    )
                except Exception as exc:
                    failures.append(method)
                    study.log(method, "export_incomplete", error=repr(exc))
                    study.log(
                        method, "export_traceback", traceback=traceback.format_exc()
                    )
                    LOGGER.error("%s has no valid new submission: %s", method, exc)
                finally:
                    study.generator.close()
        report(study)
        generation_diagnostics(study.output)
        bundle(study.output)
        if failures:
            return 1
    elif args.stage == "report":
        report(study)
    elif args.stage == "bundle":
        LOGGER.info("Artifact bundle: %s", bundle(study.output))
    elif args.stage == "diagnostics":
        LOGGER.info("Generation diagnostics: %s", generation_diagnostics(study.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
