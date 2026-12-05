"""Verify recorded predictions and optionally refit all frozen/hybrid heads."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from toxicity.data import sha256
from toxicity.phase3_core import Study, fingerprint, fit_linear, read_json
from toxicity.utils import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit-linear", action="store_true")
    args = parser.parse_args()
    study = Study()
    results = []
    for path in (study.output / "configurations").glob("*.json"):
        record = read_json(path)
        if record.get("status") == "fully_evaluated":
            study.cached(record["config_id"], record["config"])
            results.append(record)
    verification = {
        "status": "completed",
        "fully_evaluated_configurations_checked": len(results),
        "preservation": study.verify_preservation(),
        "fresh_environment": sys.executable,
    }
    if args.refit_linear:
        cache = []
        for path in (study.output / "cache/embeddings").glob("fit799-*.npz"):
            meta = read_json(path.with_suffix(".json"))
            if meta["device"] != "mps":
                continue
            with np.load(path) as z:
                if np.array_equal(z["row_ids"], study.ids):
                    cache.append((path, meta, z["embeddings"].copy()))
        if len(cache) != 1:
            raise ValueError("Expected exactly one original MPS799-row embedding cache")
        path, meta, embeddings = cache[0]
        if sha256(path) != meta["sha256"]:
            raise ValueError("Embedding cache hash changed")
        expected = fingerprint(
            {
                "texts": list(study.texts),
                "row_ids": study.ids.tolist(),
                "spec": study.manifest["EXP-08"],
                "checkpoint": study.manifest["models"]["qwen"],
                "device": "mps",
            }
        )
        if meta["fingerprint"] != expected:
            raise ValueError("Embedding cache inputs differ from protocol")
        reproduced = []
        for result in results:
            if not result["config_id"].startswith("qwen-"):
                continue
            cfg = result["config"]
            oof = np.full(study.y.shape, np.nan)
            for fold in range(5):
                fit, val = study.folds != fold, study.folds == fold
                _, pv, _ = fit_linear(
                    cfg["kind"],
                    cfg["C"],
                    cfg["alpha"],
                    study.texts[fit],
                    study.y[fit],
                    study.texts[val],
                    embeddings[fit],
                    embeddings[val],
                )
                oof[val] = pv
            with np.load(study.output / f"predictions/{result['config_id']}.npz") as z:
                if not np.array_equal(oof, z["probabilities"]):
                    raise ValueError("Refitted linear probabilities differ")
            reproduced.append(result["config_id"])
        verification["linear_refit"] = {
            "configurations": reproduced,
            "fold_fits": 5 * len(reproduced),
            "probabilities_bit_identical": True,
            "frozen_embeddings_reused": True,
            "encoder_reexecuted": False,
            "embedding_sha256": meta["sha256"],
        }
    write_json(study.output / "verification.json", verification)
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
