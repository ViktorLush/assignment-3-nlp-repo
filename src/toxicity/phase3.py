"""Sequential, resumable Phase 3 study. See the immutable manifest for rules."""

import argparse
from pathlib import Path

from .phase3_core import Study, evaluate_linear
from .utils import write_json


def run_linear(study, stage):
    if stage == "09":
        study.prior("08")
    kind = "semantic" if stage == "08" else "hybrid"
    alphas = [1.0] if stage == "08" else [1.0, 0.5, 2.0]
    expected = [(c, a) for a in alphas for c in study.manifest["C_grid"]]
    from .phase3_core import read_json

    paths = [
        study.output / f"configurations/qwen-{kind}-C{c:g}-a{a:g}.json"
        for c, a in expected
    ]
    if all(
        path.exists() and read_json(path).get("status") == "fully_evaluated"
        for path in paths
    ):
        # Each cached result still validates its full manifest and prediction hash.
        results = [evaluate_linear(study, None, kind, c, a) for c, a in expected]
        study.finish(
            stage,
            [r["config_id"] for r in results],
            highest_mean=max(results, key=lambda r: r["mean_cv_f1"])["config_id"],
        )
        return
    from .phase3_encoders import embed

    # Separate smoke artifact; never report its training predictions as CV.
    if stage == "08" and not (study.output / "smoke_qwen.json").exists():
        x = embed(study, study.texts[:8], study.ids[:8], "fit799")
        write_json(
            study.output / "smoke_qwen.json",
            {
                "status": "smoke_tested",
                "rows": 8,
                "shape": list(x.shape),
                "finite_unit_norm": True,
                "performance_estimate": False,
            },
        )
    embeddings = embed(study, study.texts, study.ids, "fit799")
    results = [
        evaluate_linear(study, embeddings, kind, c, a)
        for a in alphas
        for c in study.manifest["C_grid"]
    ]
    study.finish(
        stage,
        [r["config_id"] for r in results],
        highest_mean=max(results, key=lambda r: r["mean_cv_f1"])["config_id"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--stage",
        choices=[
            "08",
            "09",
            "smoke",
            "10A",
            "10B",
            "10C",
            "11",
            "12",
            "nested",
            "final",
            "report",
            "all",
        ],
        required=True,
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Show checkpoint and epoch progress"
    )
    args = parser.parse_args()
    from .runtime import configure_logging

    configure_logging(args.verbose)
    study = Study(args.root, args.output)
    stages = (
        [
            "08",
            "09",
            "smoke",
            "10A",
            "10B",
            "10C",
            "11",
            "12",
            "nested",
            "final",
            "report",
        ]
        if args.stage == "all"
        else [args.stage]
    )
    for stage in stages:
        study.verify_preservation()
        if stage in ("08", "09"):
            run_linear(study, stage)
        elif stage in ("smoke", "10A", "10B", "10C", "11"):
            from .phase3_neural import run_neural_stage

            run_neural_stage(study, stage)
        elif stage == "nested":
            from .phase3_nested import run

            run(study)
        else:
            from .phase3_final import run_final_stage

            run_final_stage(study, stage)


if __name__ == "__main__":
    main()
