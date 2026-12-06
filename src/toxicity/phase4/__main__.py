"""Run Phase 4 without a second interpreter or a registration ceremony.

Examples:
    python -m toxicity.phase4 check
    python -m toxicity.phase4 smoke --output /kaggle/working/phase4-run
    python -m toxicity.phase4 run --method retrieval --output /kaggle/working/phase4-run
    python -m toxicity.phase4 report --output /kaggle/working/phase4-run
"""

import argparse
import os
import sys
from pathlib import Path

# A fresh process must see these before Torch is imported.
os.environ.setdefault("USE_HUB_KERNELS", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
visible = os.environ.get("CUDA_VISIBLE_DEVICES")
if not visible:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
elif "," in visible:
    os.environ["CUDA_VISIBLE_DEVICES"] = visible.split(",")[0].strip()

from ..utils import read_json
from .experiment import Experiment, Settings, verify_dataset
from .protocol import (
    ENCODER,
    GENERATOR,
    METHODS,
    PRIOR_HYBRID_ID,
    PRIOR_HYBRID_MEAN_F1,
    candidates,
)
from .report import write_report

ROOT = Path(__file__).resolve().parents[3]


def _paths(root, args):
    defaults = {}
    config_path = root / "configs/phase4.json"
    if config_path.exists():
        defaults = read_json(config_path)

    def resolve(value, fallback):
        chosen = value if value is not None else defaults.get(fallback[0], fallback[1])
        path = Path(chosen)
        return path if path.is_absolute() else root / path

    return (
        resolve(args.train, ("train_path", "data/public_data/train.csv")),
        resolve(args.test, ("test_path", "data/test.csv")),
        resolve(args.output, ("output_dir", "artifacts/phase4/run")),
        resolve(args.cache, ("checkpoint_cache", "artifacts/phase4/hf-cache")),
    )


def _settings(root, output, cache, args):
    return Settings(
        root=root,
        output=output,
        checkpoint_cache=cache,
        generation_batch_size=args.generation_batch_size,
        embedding_batch_size=args.embedding_batch_size,
        representation_batch_size=args.representation_batch_size,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "smoke", "run", "report", "bundle"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--method", action="append", choices=METHODS)
    parser.add_argument("--config", action="append", dest="configs")
    parser.add_argument("--fold", action="append", type=int)
    parser.add_argument("--mock", action="store_true", help="Smoke the pipeline without model weights.")
    parser.add_argument("--nested-knn", action="store_true")
    parser.add_argument("--generation-batch-size", type=int, default=1)
    parser.add_argument("--embedding-batch-size", type=int, default=8)
    parser.add_argument("--representation-batch-size", type=int, default=2)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    train, test, output, cache = _paths(root, args)

    if args.command == "check":
        verify_dataset(root, train, test)
        print(f"train: {train}")
        print(f"test: {test}")
        print("rows: 1000 train, 1000 test, 799 grouped-CV, 201 historical holdout excluded")
        print(f"encoder: {ENCODER['model_id']} @ {ENCODER['revision'][:12]}")
        print(f"generator: {GENERATOR['model_id']} @ {GENERATOR['revision'][:12]}")
        print(f"candidates: {len(candidates())}")
        print(f"recorded {PRIOR_HYBRID_ID}: {PRIOR_HYBRID_MEAN_F1:.4f} mean grouped-CV macro-F1")
        return 0

    if args.command == "bundle":
        from .experiment import bundle

        print(bundle(output))
        return 0

    settings = _settings(root, output, cache, args)
    if args.mock:
        if args.command != "smoke":
            raise ValueError("--mock is only valid for smoke")
        experiment = Experiment.demo(settings)
    else:
        experiment = Experiment.from_official(settings, train, test)

    if args.command == "smoke":
        experiment.smoke(mock=args.mock)
        print(f"smoke passed: {output / 'smoke.json'}")
        return 0
    if args.command == "report":
        print(write_report(experiment))
        return 0
    experiment.run(
        methods=args.method or METHODS,
        config_ids=args.configs,
        folds=args.fold,
        nested_knn=args.nested_knn,
    )
    print(write_report(experiment))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
