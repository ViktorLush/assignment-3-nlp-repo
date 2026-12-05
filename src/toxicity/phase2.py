"""Sequential, resumable ablation study; never invokes the Phase 1 runner."""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .data import CULTURES, load_train, sha256
from .metrics import evaluate
from .models import MODEL_CONFIG, make_model, predict
from .phase2_core import (
    ALPHAS,
    C_GRID,
    REPRESENTATIONS,
    config,
    evaluate_candidate,
    grouped_folds,
    select_one_se,
    validate_folds,
)
from .utils import environment, utc_now, write_json
from .validation import validate_split


class Study:
    def __init__(
        self,
        train="data/public_data/train.csv",
        phase1="artifacts/phase1",
        output="artifacts/phase2",
    ):
        self.train_path, self.phase1, self.output = (
            Path(train),
            Path(phase1),
            Path(output),
        )
        self.output.mkdir(parents=True, exist_ok=True)
        self.split = json.loads((self.phase1 / "split.json").read_text())
        frame, y = load_train(self.train_path)
        if sha256(self.train_path) != self.split["train_sha256"]:
            raise ValueError("Training data fingerprint differs from Phase 1")
        ids = np.asarray(self.split["fitting_indices"], dtype=int)
        holdout = np.asarray(self.split["validation_indices"], dtype=int)
        groups = np.asarray(self.split["group_ids"], dtype=int)
        validate_split(y, groups, ids, holdout)
        if len(ids) != 799 or len(holdout) != 201:
            raise ValueError("Expected the frozen 799/201 Phase 1 split")
        # Candidate evaluation receives only the fitting rows.
        self.texts = frame["Input Data"].to_numpy()[ids]
        self.y, self.ids, self.groups = y[ids], ids, groups[ids]
        self.embeddings = None
        self.manifest_path = self.output / "experiment_manifest.json"
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text())
            if self.manifest["train_sha256"] != sha256(self.train_path):
                raise ValueError("Manifest data fingerprint mismatch")
            self.verify_preservation()
            with np.load(self.output / "cv_splits.npz") as z:
                if not np.array_equal(z["row_ids"], self.ids) or not np.array_equal(
                    z["y_true"], self.y
                ):
                    raise ValueError("CV cache alignment mismatch")
                self.folds = z["fold_ids"].copy()
            validate_folds(self.y, self.groups, self.folds)

    def log(self, event, **fields):
        path = self.output / "execution_log.json"
        records = json.loads(path.read_text()) if path.exists() else []
        records.append({"at_utc": utc_now(), "event": event, **fields})
        write_json(path, records)

    def verify_preservation(self):
        from .preservation import verify_files

        return verify_files(Path.cwd(), self.manifest["preserved_files"])

    def initialize(self):
        if self.manifest_path.exists():
            return self.manifest
        gate = json.loads((self.output / "sources/permission_gate.json").read_text())
        if gate["status"] != "permitted":
            raise ValueError(
                "Encoder permission must be recorded before preregistration"
            )
        self.folds = grouped_folds(self.y, self.groups)
        files = [p for p in self.phase1.rglob("*") if p.is_file()]
        files += [
            p
            for p in Path("data").rglob("*")
            if p.is_file() and p.suffix in (".csv", ".md")
        ]
        files += [p for p in Path("info").glob("*.pdf")]
        files += [
            p
            for p in Path("src/toxicity").glob("*.py")
            if not p.name.startswith("phase2")
        ]
        files += [
            p
            for p in [
                Path("AGENTS.md"),
                Path("artifacts/submission.zip"),
                Path("assignment3_phase1.ipynb"),
                Path("requirements.txt"),
                Path("requirements.lock.txt"),
            ]
            if p.exists()
        ]
        candidates = [config(rep, c) for rep in REPRESENTATIONS for c in C_GRID]
        candidates += [
            config(rep, c, "apostrophe")
            for rep in ("word", "word_char")
            for c in C_GRID
        ]
        manifest = {
            "created_before_model_runs_at_utc": utc_now(),
            "train_sha256": sha256(self.train_path),
            "phase1_split_sha256": sha256(self.phase1 / "split.json"),
            "preserved_files": {str(p): sha256(p) for p in sorted(set(files))},
            "environment_at_registration": environment(),
            "seed": 42,
            "fold_count": 5,
            "cv_protocol": "Group-level iterative stratification using presence of each of ten culture/class events; preserve Phase 1 groups and outer fitting rows",
            "primary_metric": "Mean inner-fold official Macro F1; sample SD (ddof=1); pooled OOF additionally reported",
            "selection_rule": "One standard error: shortlist mean >= best mean - SD(best)/sqrt(5). Prefer lexical over semantic over hybrid; word over char over both; original tokenizer; smaller C; alpha nearest 1. This is a simplicity heuristic, not a significance test.",
            "C_grid": C_GRID,
            "lexical_candidates": candidates,
            "base_model_config": MODEL_CONFIG,
            "fixed_settings": "Five independent L2 logistic heads, liblinear, random_state=42, tol=1e-4, max_iter=1000, threshold>=0.5. No tuning on holdout/test.",
            "sequence": {
                "EXP-00": {
                    "parent": "Phase 1",
                    "hypothesis": "Exact baseline reproduces saved holdout predictions and supplies inner-CV reference",
                    "config": config(),
                },
                "EXP-01": {
                    "parent": "EXP-00",
                    "change": "Only C over declared grid; choose by one-SE rule",
                },
                "EXP-02": {
                    "parent": "EXP-01",
                    "change": "Only lexical representation at C=1 and EXP-01 C, then independently optimize C for each representation and jointly select by one-SE",
                },
                "EXP-03": {
                    "parent": "EXP-02 word-containing winner (diagnostic if overall winner is char-only)",
                    "change": "Only word tokenizer at fixed selected C; normalize curly apostrophes, preserve internal apostrophes, keep single-character token exclusion. Retune C over grid only if primary one-SE comparison retains alternative.",
                },
                "EXP-04": {
                    "parent": "EXP-02/03",
                    "change": "Freeze one-SE selection between feature winner and supported tokenizer candidate; no further search",
                },
                "EXP-05": {
                    "parent": "EXP-00/04",
                    "change": "Frozen normalized MiniLM embeddings replace lexical features; C=1; diagnostic scaling difference acknowledged",
                },
                "EXP-06": {
                    "parent": "EXP-05",
                    "change": "Only embedding-head C over identical grid, select by one-SE",
                },
                "EXP-07": {
                    "parent": "EXP-04",
                    "change": "Add frozen embeddings at C=lexical winner C, alpha=1; compare semantic-only at same C too. If fixed hybrid mean >= max(individual optimized means)-SE(best individual), search declared alpha x C grid, otherwise stop hybrid tuning.",
                },
            },
            "encoder": {
                "model_id": gate["checkpoint"],
                "revision": gate["revision"],
                "license": gate["license"],
                "permission_source": gate["permission_source"],
                "pooling": "attention-mask mean pooling",
                "normalization": "L2 row normalization",
                "dimensions": 384,
                "max_length": 256,
                "batch_size": 32,
                "device": "cpu",
                "dtype": "float32",
                "seed": 42,
                "input": "Original unmodified text; no query prefix; checkpoint's own tokenizer",
                "frozen": True,
            },
            "hybrid": {
                "alphas": ALPHAS,
                "C_grid": C_GRID,
                "lexical_scaling": "Original individual TF-IDF blocks stay L2 normalized; no additional learned scaling",
                "semantic_weight": "alpha * sqrt(number of lexical branches), matching nominal block norms; sparse hstack, no TF-IDF densification",
                "selection": "One-SE; pure lexical preferred over semantic over hybrid if within uncertainty",
            },
            "final_selection": "One-SE across frozen lexical winner, independently regularized semantic winner and hybrid winner. Freeze before final holdout batch. Do not revise based on holdout ranking.",
            "candidate_export": "If retained final config differs from original and has strictly higher inner-CV mean, refit on all 1000 train rows and export a separate phase2 ZIP; otherwise retain Phase 1 archive",
            "diagnostics": {
                "bootstrap": {
                    "repetitions": 1000,
                    "seed": 42,
                    "unit": "group resampled within fold",
                    "interval": "paired pooled F1 percentile 95%; descriptive after selection",
                },
                "character_bins": [0, 80, 120, 160, 1000000],
                "second_person_regex": r"\b(?:you|your|yours|yourself|yourselves)\b",
                "examples": "At most 3 examples per transition per culture, ascending original row ID; save locally for independent review, never use as selection criteria",
            },
            "claims_to_verify": {
                "Grok_full_review": "Not found in repository; pasted summary only",
                "Grok_in_sample_f1": 0.9795,
                "owner_reported_codabench_f1": 0.658505219039076,
                "leaderboard_evidence": "Owner report only; no ID/link/screenshot verified. Not used for selection.",
            },
            "limitations": "OOF selection diagnostics are not unbiased generalization estimates. Previously inspected holdout is not independent of hypothesis development. No statistical-established improvement is assumed.",
        }
        write_json(self.manifest_path, manifest)
        self.manifest = manifest
        arrays = {
            "row_ids": self.ids,
            "fold_ids": self.folds,
            "group_ids": self.groups,
            "y_true": self.y,
        }
        diagnostics = []
        for fold in range(5):
            fit, val = self.folds != fold, self.folds == fold
            arrays[f"train_{fold}"] = self.ids[fit]
            arrays[f"validation_{fold}"] = self.ids[val]
            diagnostics.append(
                {
                    "fold": fold,
                    "training_rows": int(fit.sum()),
                    "validation_rows": int(val.sum()),
                    "training_positive_counts": self.y[fit].sum(axis=0).tolist(),
                    "validation_positive_counts": self.y[val].sum(axis=0).tolist(),
                    "training_groups": len(np.unique(self.groups[fit])),
                    "validation_groups": len(np.unique(self.groups[val])),
                    "group_overlap": 0,
                    "validation_combinations": len(np.unique(self.y[val], axis=0)),
                }
            )
        np.savez_compressed(self.output / "cv_splits.npz", **arrays)
        write_json(self.output / "cv_diagnostics.json", diagnostics)
        self.log(
            "preregistered",
            manifest_sha256=sha256(self.manifest_path),
            command=sys.orig_argv,
        )
        print(
            "Preregistered candidates and one-SE rule; five grouped folds saved before model training",
            flush=True,
        )
        return manifest

    def evaluate(self, cfg):
        if not self.manifest_path.exists():
            raise ValueError("Run init first")
        if cfg["kind"] == "lexical" and cfg not in self.manifest["lexical_candidates"]:
            raise ValueError("Lexical configuration was not preregistered")
        return evaluate_candidate(
            cfg,
            self.texts,
            self.y,
            self.ids,
            self.groups,
            self.folds,
            self.output,
            sha256(self.manifest_path),
            self.embeddings,
        )

    def stage_path(self, stage):
        return self.output / "stages" / f"EXP-{stage}.json"

    def prior(self, stage):
        data = json.loads(self.stage_path(stage).read_text())
        if data["status"] != "completed":
            raise ValueError(f"EXP-{stage} is not complete")
        return data

    def result(self, identifier):
        return json.loads(
            (self.output / "configurations" / f"{identifier}.json").read_text()
        )

    def finish(self, stage, **fields):
        data = {
            "experiment": f"EXP-{stage}",
            "status": "completed",
            "completed_at_utc": utc_now(),
            **fields,
        }
        write_json(self.stage_path(stage), data)
        self.log("experiment_completed", **data)
        print(f"EXP-{stage} completed: {fields.get('selected', '')}", flush=True)
        return data

    def exp00(self):
        frame, y = load_train(self.train_path)
        texts = frame["Input Data"].to_numpy()
        ids, val = self.ids, np.asarray(self.split["validation_indices"], dtype=int)
        with np.load(self.phase1 / "validation_predictions.npz") as z:
            if not (
                np.array_equal(z["row_indices"], val)
                and np.array_equal(z["y_true"], y[val])
            ):
                raise ValueError("Stored Phase 1 validation alignment mismatch")
            stored = z["y_pred"].copy()
        recorded = json.loads((self.phase1 / "metrics.json").read_text())[-1]["metric"]
        if evaluate(y[val], stored) != recorded:
            raise ValueError("Saved Phase 1 metric does not reproduce")
        tick = time.perf_counter()
        model = make_model().fit(texts[ids], y[ids])
        train_predictions = predict(model, texts[ids])
        holdout_predictions = predict(model, texts[val])
        if not np.array_equal(stored, holdout_predictions):
            raise ValueError("Exact Phase 1 baseline predictions did not reproduce")
        dimensions = {
            name: len(v.vocabulary_)
            for name, v in model.named_steps["features"].transformer_list
        }
        reproduction = {
            "training": evaluate(y[ids], train_predictions),
            "holdout": evaluate(y[val], holdout_predictions),
            "identical_saved_holdout_predictions": True,
            "feature_counts": dimensions,
            "total_dimensions": sum(dimensions.values()),
            "training_and_inference_seconds": time.perf_counter() - tick,
            "holdout_exception": "EXP-00 explicitly verifies the already-recorded baseline only; no new candidate evaluated here",
        }
        # Inspect word-feature coefficients without adding model rules or printing text.
        words = (
            model.named_steps["features"].transformer_list[0][1].get_feature_names_out()
        )
        heads = model.named_steps["classifier"].estimators_
        ranks = {}
        for word in ("you", "your", "re", "ve", "don", "won"):
            position = np.flatnonzero(words == word)
            if len(position):
                j = int(position[0])
                ranks[word] = {
                    culture: {
                        "coefficient": float(head.coef_[0, j]),
                        "absolute_rank_in_word_branch": int(
                            (
                                np.abs(head.coef_[0, : len(words)])
                                > abs(head.coef_[0, j])
                            ).sum()
                            + 1
                        ),
                    }
                    for culture, head in zip(CULTURES, heads)
                }
        reproduction["word_coefficient_diagnostics"] = ranks
        reproduction["claim_limit"] = (
            "Large coefficients do not establish causal shortcuts or semantic error mechanisms. Implicit/compositional toxicity has not been manually annotated."
        )
        write_json(self.output / "baseline_reproduction.json", reproduction)
        original = self.evaluate(config())
        return self.finish(
            "00",
            parent="Phase 1",
            hypothesis="Original model reproduces; establish inner-CV reference",
            selected=original["config_id"],
            configurations=[original["config_id"]],
            reproduction=reproduction,
        )

    def exp01(self):
        original = self.prior("00")["selected"]
        results = [self.evaluate(config(C=c)) for c in C_GRID]
        winner, selection = select_one_se(results)
        return self.finish(
            "01",
            parent=original,
            hypothesis="Stronger L2 may improve generalization; only C changes",
            selected=winner["config_id"],
            selection=selection,
            configurations=[r["config_id"] for r in results],
        )

    def exp02(self):
        previous = self.prior("01")
        regularized_c = self.result(previous["selected"])["config"]["C"]
        controlled = []
        for c in sorted(set([1.0, regularized_c])):
            controlled.extend(self.evaluate(config(rep, c)) for rep in REPRESENTATIONS)
        results = [
            self.evaluate(config(rep, c)) for rep in REPRESENTATIONS for c in C_GRID
        ]
        independently_selected = {
            rep: select_one_se(
                [r for r in results if r["config"]["representation"] == rep]
            )[1]
            for rep in REPRESENTATIONS
        }
        winner, selection = select_one_se(results)
        return self.finish(
            "02",
            parent=previous["selected"],
            hypothesis="Measure word and character contributions at fixed C, then with independent regularization",
            controlled=[r["config_id"] for r in controlled],
            independently_optimized=independently_selected,
            selected=winner["config_id"],
            selection=selection,
            configurations=[r["config_id"] for r in results],
        )

    def exp03(self):
        previous = self.prior("02")
        feature_winner = self.result(previous["selected"])
        word_options = [
            self.result(cid)
            for cid in previous["configurations"]
            if self.result(cid)["config"]["representation"] != "char"
        ]
        parent = (
            feature_winner
            if feature_winner["config"]["representation"] != "char"
            else select_one_se(word_options)[0]
        )
        alternative = self.evaluate({**parent["config"], "tokenizer": "apostrophe"})
        primary, primary_rule = select_one_se([parent, alternative])
        supported = primary["config"]["tokenizer"] == "apostrophe"
        results = [parent, alternative]
        chosen = parent
        if supported:
            retuned = [self.evaluate({**alternative["config"], "C": c}) for c in C_GRID]
            results.extend(retuned)
            chosen, retune_rule = select_one_se([parent, *retuned])
        else:
            retune_rule = {
                "status": "not_run",
                "reason": "Primary one-SE comparison did not support changing tokenizer",
            }
        diagnostic = feature_winner["config"]["representation"] == "char"
        return self.finish(
            "03",
            parent=parent["config_id"],
            hypothesis="Only word tokenization changes; character processing is unchanged",
            diagnostic_only=diagnostic,
            primary_alternative=alternative["config_id"],
            primary_selection=primary_rule,
            alternative_supported=supported,
            retuning=retune_rule,
            selected=chosen["config_id"],
            configurations=list(dict.fromkeys(r["config_id"] for r in results)),
        )

    def exp04(self):
        features, tokens = self.prior("02"), self.prior("03")
        options = [self.result(features["selected"])]
        if not tokens["diagnostic_only"]:
            options.append(self.result(tokens["selected"]))
        winner, selection = select_one_se(options)
        # Reuse identical completed folds; no new experiment is falsely claimed.
        verified = self.evaluate(winner["config"])
        return self.finish(
            "04",
            parent=features["selected"],
            hypothesis="Consolidate only supported lexical modifications",
            selected=verified["config_id"],
            selection=selection,
            configurations=list(dict.fromkeys(r["config_id"] for r in options)),
            note="Frozen before embedding generation. Identical configurations reuse verified OOF runs; no extra refit claimed.",
        )

    def load_fitting_embeddings(self):
        from .phase2_embeddings import embed_texts

        self.embeddings = embed_texts(self.output, self.texts, self.ids, "fit799")

    def exp05(self):
        self.prior("04")
        self.load_fitting_embeddings()
        result = self.evaluate(config(kind="semantic"))
        return self.finish(
            "05",
            parent=self.prior("00")["selected"],
            hypothesis="Frozen semantic representation replaces lexical features at C=1; diagnostic, effective regularization differs with scale",
            selected=result["config_id"],
            configurations=[result["config_id"]],
            lexical_reference=self.prior("04")["selected"],
            note="Encoder frozen; original texts; mask-mean pooling, 384 dimensions, L2 normalization, max_length=256; no external training data downloaded",
        )

    def exp06(self):
        self.prior("05")
        self.load_fitting_embeddings()
        results = [self.evaluate(config(C=c, kind="semantic")) for c in C_GRID]
        winner, selection = select_one_se(results)
        return self.finish(
            "06",
            parent=self.prior("05")["selected"],
            hypothesis="Only C changes for frozen semantic features; compare independently regularized representations",
            selected=winner["config_id"],
            selection=selection,
            configurations=[r["config_id"] for r in results],
        )

    def exp07(self):
        lexical = self.result(self.prior("04")["selected"])
        semantic = self.result(self.prior("06")["selected"])
        self.load_fitting_embeddings()
        cfg = {**lexical["config"], "kind": "hybrid", "alpha": 1.0}
        fixed = self.evaluate(cfg)
        semantic_same_c = self.evaluate(config(C=cfg["C"], kind="semantic"))
        best_individual = max([lexical, semantic], key=lambda r: r["mean_cv_f1"])
        cutoff = best_individual["mean_cv_f1"] - best_individual["se_cv_f1"]
        warranted = fixed["mean_cv_f1"] >= cutoff
        results = [fixed]
        if warranted:
            results.extend(
                self.evaluate({**cfg, "C": c, "alpha": alpha})
                for alpha in ALPHAS
                for c in C_GRID
            )
        unique = {r["config_id"]: r for r in results}
        winner, selection = select_one_se(list(unique.values()))
        return self.finish(
            "07",
            parent=lexical["config_id"],
            hypothesis="Add semantic features to unchanged lexical block; fixed-weight comparison then conditional predefined weight/C grid",
            selected=winner["config_id"],
            selection=selection,
            fixed_weight_configuration=fixed["config_id"],
            semantic_same_C_control=semantic_same_c["config_id"],
            optimized_semantic_reference=semantic["config_id"],
            tuning_condition={
                "cutoff": cutoff,
                "fixed_hybrid_mean": fixed["mean_cv_f1"],
                "grid_warranted": warranted,
            },
            configurations=list(unique),
        )

    def finalize(self, test_path="data/test.csv"):
        from .phase2_final import finalize

        return finalize(self, test_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=[
            "init",
            "00",
            "01",
            "02",
            "03",
            "04",
            "05",
            "06",
            "07",
            "final",
            "all",
        ],
        required=True,
    )
    parser.add_argument("--train", default="data/public_data/train.csv")
    parser.add_argument("--phase1", default="artifacts/phase1")
    parser.add_argument("--output", default="artifacts/phase2")
    parser.add_argument("--test", default="data/test.csv")
    args = parser.parse_args()
    study = Study(args.train, args.phase1, args.output)
    study.log(
        "invoked",
        command=sys.orig_argv,
        stage=args.stage,
        phase2_source_sha256={
            p.name: sha256(p) for p in Path(__file__).parent.glob("phase2*.py")
        },
    )
    try:
        with threadpool_limits(limits=1):
            if args.stage == "all":
                study.initialize()
                for stage in ("00", "01", "02", "03", "04", "05", "06", "07"):
                    if study.stage_path(stage).exists():
                        study.prior(stage)
                        continue
                    getattr(study, f"exp{stage}")()
                study.finalize(args.test)
            elif args.stage == "init":
                study.initialize()
            elif args.stage == "final":
                study.finalize(args.test)
            else:
                getattr(study, f"exp{args.stage}")()
        study.verify_preservation()
    except Exception:
        study.log("failed", stage=args.stage, traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
