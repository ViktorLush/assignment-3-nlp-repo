"""Build Phase 3 tables and discussion exclusively from executed artifacts."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import CULTURES
from .phase2_core import paired_comparison
from .phase3_core import read_json
from .phase3_final import ORIGINAL, completed, load_probs
from .utils import write_json


def main_results(study, results):
    identifiers = {
        ORIGINAL,
        "semantic-wc-original-C0.3-a1",
        "hybrid-w-original-C0.1-a1",
    }
    for kind in ("semantic", "hybrid"):
        candidates = [
            r
            for r in results
            if r["config"]["kind"] == kind and r["config_id"].startswith("qwen-")
        ]
        if candidates:
            identifiers.add(max(candidates, key=lambda r: r["mean_cv_f1"])["config_id"])
    identifiers.add("qwen-semantic-C1-a1")
    identifiers.update(
        r["config_id"] for r in results if r["config"]["kind"] in ("neural", "ensemble")
    )
    return [r for r in results if r["config_id"] in identifiers]


def parameters(result):
    if result["config"]["kind"] == "ensemble":
        return 0  # Fixed averaging adds no fitted parameters.
    if result["config"]["kind"] == "neural":
        return result["folds"][0]["refit"]["info"]["trainable_parameters"]
    values = [f.get("trainable_parameters") for f in result["folds"]]
    if all(v is not None for v in values):
        return int(round(np.mean(values)))
    if all("total_dimensions" in f for f in result["folds"]):
        return int(
            round(np.mean([5 * (f["total_dimensions"] + 1) for f in result["folds"]]))
        )
    return None


def comparison(study, base_id, candidate_id):
    identifier = f"{candidate_id}__vs__{base_id}"
    path = study.output / f"paired_diagnostics/{identifier}.json"
    if path.exists():
        return read_json(path)
    bp, cp = load_probs(study, base_id), load_probs(study, candidate_id)
    base, candidate = (bp >= 0.5).astype(int), (cp >= 0.5).astype(int)
    result = paired_comparison(
        study.y, base, candidate, study.groups, study.folds, 1000
    )
    write_json(path, result)
    rows = []
    for i, culture in enumerate(CULTURES):
        bc, cc = base[:, i] == study.y[:, i], candidate[:, i] == study.y[:, i]
        masks = {
            "both_correct": bc & cc,
            "corrected": ~bc & cc,
            "introduced": bc & ~cc,
            "both_wrong": ~bc & ~cc,
        }
        for transition, mask in masks.items():
            positions = np.flatnonzero(mask)
            positions = positions[np.argsort(study.ids[positions])][:2]
            for k in positions:
                rows.append(
                    {
                        "row_id": int(study.ids[k]),
                        "fold": int(study.folds[k]),
                        "group_id": int(study.groups[k]),
                        "culture": culture,
                        "transition": transition,
                        "text": study.texts[k],
                        "truth": int(study.y[k, i]),
                        "baseline_probability": float(bp[k, i]),
                        "candidate_probability": float(cp[k, i]),
                    }
                )
    pd.DataFrame(rows).to_csv(path.with_suffix(".examples.csv"), index=False)
    return result


def build_report(study):
    results = completed(study)
    mains = main_results(study, results)
    rows = []
    folds = []
    cultures = []
    for r in results:
        row = {
            "config_id": r["config_id"],
            "representation": r["config"]["kind"],
            "adaptation": r["config"].get("adaptation", "none"),
            "trainable_parameters": parameters(r),
            "mean_train_f1": r["mean_train_f1"],
            "mean_cv_f1": r["mean_cv_f1"],
            "std_cv_f1": r["std_cv_f1"],
            "generalization_gap": r["generalization_gap"],
            "runtime_seconds": r["runtime_seconds"],
            "pooled_oof_f1": r["pooled_oof"]["macro_f1"],
            "seed": r["config"].get("seed", 42),
        }
        for culture in CULTURES:
            row[culture] = float(
                np.mean([f["validation"]["per_culture"][culture] for f in r["folds"]])
            )
            cultures.append(
                {
                    "config_id": r["config_id"],
                    "culture": culture,
                    "mean_fold_f1": row[culture],
                    "pooled_oof_f1": r["pooled_oof"]["per_culture"][culture],
                }
            )
        for f in r["folds"]:
            folds.append(
                {
                    "config_id": r["config_id"],
                    "fold": f["fold"],
                    "train_f1": f["train"]["macro_f1"] if f.get("train") else None,
                    "validation_f1": f["validation"]["macro_f1"],
                    "selected_epoch": f.get("selected_epoch"),
                    "train_loss": f.get("training_loss_eval_mode"),
                    "validation_loss": f.get("validation_loss"),
                    "optimizer_steps": f.get("refit", {}).get("optimizer_steps"),
                    "fit_seconds": f.get("refit", {}).get(
                        "runtime_seconds",
                        f.get("runtime_seconds", f.get("fit_seconds")),
                    ),
                }
            )
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("mean_cv_f1", ascending=False)
    table.to_csv(study.output / "experiment_results.csv", index=False)
    pd.DataFrame(folds).to_csv(study.output / "fold_metrics.csv", index=False)
    pd.DataFrame(cultures).to_csv(study.output / "culture_metrics.csv", index=False)
    adaptation = table[
        table.config_id.isin(
            [f"deberta-{a}-five-seed42" for a in ("frozen", "last2", "full")]
        )
    ]
    adaptation.to_csv(study.output / "adaptation_ablation.csv", index=False)
    costs = []
    for r in results:
        if r["config"]["kind"] != "neural":
            continue
        fits = [f[part] for f in r["folds"] for part in ("stop_fit", "refit")]
        curves = [epoch for fit in fits for epoch in fit["curves"]]
        costs.append(
            {
                "config_id": r["config_id"],
                "trainable_parameters": parameters(r),
                "optimizer_steps": sum(c["optimizer_steps"] for c in curves),
                "processed_sequences": sum(c["processed_sequences"] for c in curves),
                "processed_tokens": sum(c["processed_tokens"] for c in curves),
                "epochs_across_stopping_and_refits": len(curves),
                "runtime_seconds": r["runtime_seconds"],
            }
        )
    pd.DataFrame(costs).to_csv(
        study.output / "neural_compute_comparison.csv", index=False
    )
    selected = (
        read_json(study.output / "model_selection.json")
        if (study.output / "model_selection.json").exists()
        else None
    )
    look = {r["config_id"]: r for r in results}
    base = look[ORIGINAL]
    qwen = max(
        (r for r in results if r["config_id"].startswith("qwen-semantic")),
        key=lambda r: r["mean_cv_f1"],
    )
    hybrid = max(
        (r for r in results if r["config_id"].startswith("qwen-hybrid")),
        key=lambda r: r["mean_cv_f1"],
    )
    paired = {}
    for r in mains:
        if r["config_id"] != ORIGINAL and r["config"].get("seed", 42) == 42:
            paired[r["config_id"]] = comparison(study, ORIGINAL, r["config_id"])
    special = [
        (qwen["config_id"], hybrid["config_id"]),
        ("deberta-frozen-five-seed42", "deberta-last2-five-seed42"),
        ("deberta-last2-five-seed42", "deberta-full-five-seed42"),
        ("deberta-full-five-seed42", "deberta-full-culture-seed42"),
    ]
    for r in mains:
        if r["config"]["kind"] == "ensemble":
            special.append((r["config"]["neural"], r["config_id"]))
    for parent, child in special:
        if parent in look and child in look:
            comparison(study, parent, child)
    subset = table[table.config_id.isin([r["config_id"] for r in mains])]
    slices = []
    for r in mains:
        d = r["diagnostics"]
        for name, value in d["slices"].items():
            if value.get("rows"):
                slices.append(
                    {
                        "config_id": r["config_id"],
                        "slice": name,
                        "rows": value["rows"],
                        "pooled_f1": value["official"]["macro_f1"],
                        "label_error_rate": value["label_error_rate"],
                    }
                )
    pd.DataFrame(slices).to_csv(study.output / "slice_metrics.csv", index=False)
    plots = study.output / "plots"
    plots.mkdir(exist_ok=True)
    for name, frame in [
        ("main_comparison", subset),
        ("adaptation_ablation", adaptation),
    ]:
        fig, ax = plt.subplots(figsize=(11, max(3, len(frame) * 0.35)))
        positions = np.arange(len(frame))
        ax.barh(positions, frame.mean_cv_f1, xerr=frame.std_cv_f1, capsize=3)
        ax.set_yticks(positions, frame.config_id)
        ax.set_xlabel(
            "Mean grouped-CV class-macro F1 (error bars: fold SD, not significance)"
        )
        ax.set_xlim(0, 1)
        fig.tight_layout()
        fig.savefig(plots / f"{name}.png", dpi=150)
        plt.close(fig)

    def score(identifier):
        return look[identifier]["mean_cv_f1"] if identifier in look else None

    answers = []
    answers.append(
        f"1. Stronger frozen vs MiniLM: {qwen['mean_cv_f1']:.6f} vs {score('semantic-wc-original-C0.3-a1'):.6f}. Point improvement; both use fixed folds and independently selected C."
    )
    answers.append(
        f"2. Stronger frozen vs original TF-IDF: {qwen['mean_cv_f1']:.6f} vs {base['mean_cv_f1']:.6f}."
    )
    answers.append(
        f"3. Hybrid complementarity: best hybrid {hybrid['mean_cv_f1']:.6f}, stronger frozen {qwen['mean_cv_f1']:.6f}; paired diagnostics distinguish corrected and introduced errors. Small differences remain selection-dependent."
    )
    for number, parent, child, label in [
        (
            4,
            "deberta-frozen-five-seed42",
            "deberta-last2-five-seed42",
            "Partial vs frozen",
        ),
        (5, "deberta-last2-five-seed42", "deberta-full-five-seed42", "Full vs partial"),
        (
            6,
            "deberta-full-five-seed42",
            "deberta-full-culture-seed42",
            "Culture conditioning vs five outputs",
        ),
    ]:
        answers.append(
            f"{number}. {label}: "
            + (
                f"{score(child):.6f} vs {score(parent):.6f}; delta {score(child) - score(parent):+.6f}."
                if child in look and parent in look
                else "Not fully evaluated; no effectiveness conclusion."
            )
        )
    chosen = look[selected["selected_config"]] if selected else None
    if chosen:

        def slice_score(r, name):
            return r["diagnostics"]["slices"][name]["official"]["macro_f1"]

        answers.append(
            f"7. Selected disputed/unanimous pooled OOF F1: {slice_score(chosen, 'disputed'):.6f}/{slice_score(chosen, 'unanimous'):.6f}; original {slice_score(base, 'disputed'):.6f}/{slice_score(base, 'unanimous'):.6f}. These are secondary diagnostics; overall mean CV remains primary."
        )
    else:
        answers.append("7. Final selection pending.")
    ens = [r for r in mains if r["config"]["kind"] == "ensemble"]
    answers.append(
        "8. Ensemble: "
        + (
            "; ".join(
                f"{r['mean_cv_f1']:.6f} vs neural parent {score(r['config']['neural']):.6f}, original {base['mean_cv_f1']:.6f}; equal weights fixed, no learned stacking"
                for r in ens
            )
            if ens
            else "Not fully evaluated."
        )
    )
    repeats = (
        read_json(study.output / "seed_repeats.json")
        if (study.output / "seed_repeats.json").exists()
        else {}
    )
    nested_path = study.output / "nested_frozen/result.json"
    if nested_path.exists():
        nested = read_json(nested_path)
        nested_text = (
            f"Restricted frozen/hybrid procedure: mean outer-fold F1 {nested['mean_outer_f1']:.6f}, "
            f"fold SD {nested['std_outer_f1']:.6f}. Each of five outer folds selected among the same20"
            "registered choices using four grouped inner folds. This evaluates only that restricted procedure,"
            "not complete neural/backbone selection. The supplementary protocol was recorded after ordinary"
            "Qwen CV results were seen and before nested fits; it is not untouched confirmation. "
            "See nested_frozen/result.json and nested_frozen/predictions.npz. It cannot change global choice or export."
        )
    else:
        nested_text = "Restricted frozen-family nested diagnostic has not completed; no result is inferred."
    answers.append(
        "9. Fold and seed consistency: "
        + (
            f"selected improves {selected['paired_comparison']['folds_improved']}/5 folds vs original. "
            if selected
            else ""
        )
        + json.dumps(repeats)
        + ". Fold SD is descriptive and overlapping training sets prevent treating folds as independent replications."
    )
    answers.append(
        "10. Retain: "
        + (
            selected["selected_config"]
            + " under the single registered maximum-mean rule; historical holdout cannot change this."
            if selected
            else "Selection pending."
        )
    )
    answers.append(
        "11. Candidate export: "
        + (
            str(selected["export_criterion_met"])
            + " under the registered mean-delta/fold-consistency/descriptive-bootstrap rule; this does not establish independent significance."
            if selected
            else "Pending."
        )
    )
    tablecols = [
        "config_id",
        "adaptation",
        "trainable_parameters",
        "mean_cv_f1",
        *CULTURES,
        "runtime_seconds",
    ]

    def md(frame, cols):
        # Avoid an otherwise unnecessary tabulate dependency.
        lines = [
            "| " + " | ".join(cols) + " |",
            "|" + "|".join(["---"] * len(cols)) + "|",
        ]
        for _, r in frame.iterrows():
            lines.append(
                "| "
                + " | ".join(
                    f"{r[c]:.6f}"
                    if isinstance(r[c], float) and np.isfinite(r[c])
                    else str(r[c])
                    for c in cols
                )
                + " |"
            )
        return "\n".join(lines)

    hold = []
    for p in (study.output / "holdout").glob("*.json"):
        r = read_json(p)
        hold.append(
            {
                "config_id": r["config_id"],
                "historical_holdout_f1": r["diagnostics"]["official"]["macro_f1"],
            }
        )
    pd.DataFrame(hold).to_csv(study.output / "holdout_results.csv", index=False)
    text = (
        f"""# Phase 3 — measured sequential study

The primary target is the mean of five binary class-macro F1 scores, fixed culture order Ethiopia, India, Italy, Nigeria, Russia. Annotation targets do not describe universal national opinions.

## Protocol and source status

The manifest was frozen before Phase 3 fitting: `{study.manifest_hash}`. All comparisons reuse the identical five near-duplicate-group-preserving folds over799 texts from Phase2. CV means below are mean fold scores; per-culture columns use the same aggregation. Pooled OOF scores and slices are separately labeled. These are selection diagnostics. The201-row holdout was inspected in earlier work and is historical only. Test inputs are used only after frozen selection for inference.

One global maximum-mean ranking, zero complexity tolerance, exact-tie complexity ordering applied once. No hierarchical one-SE filtering. Original, fixed earlier MiniLM and earlier selected hybrid are eligible references; every new registered seed42 configuration is eligible. Highest measured configuration and retained configuration are recorded explicitly. No thresholds, lexical features or embedding checkpoints were searched outside the manifest. Neural encoder LR2e-5, head LR1e-4, AdamW, effective batch16, microbatch4, up to5 epochs, weight decay0.01, warmup10%, clip1, float32 and threshold0.5. Stop groups are split inside each fitting fold; the lowest internal-stop BCE chooses epochs, followed by a fresh fit using the whole fitting partition. No outer-fold early stopping. Final epochs are rounded median selected epochs. Frozen control includes the trainable official ContextPooler and classifier; encoder dropout remains on during training in every adaptation.

Full nested architecture selection was not executed: single shared-memory device, at least fivefold added neural cost. No unbiased selection-procedure estimate is claimed. Existing folds and all labeled data informed earlier hypotheses. Group bootstrap intervals are descriptive after selection, conditional on saved predictions, with1000 group resamples within fold; overlapping training sets and multiple comparisons limit their interpretation.

Public competition metadata, assignment/rubric, input description and pinned model cards were read. Exact revisions/licenses are in `sources/` and the manifest. Qwen uses official last-nonpadding pooling and L2 normalization, original text, no instruction,1024dimensions. Hybrid concatenates a unit-normalized complete original lexical block with alpha times the unit semantic block, using sparse matrices; alpha1 is equal block norm. Fit vectorizers use only each fitting fold. Qwen normalization contains no learned fitting statistics. DeBERTa's public pretraining heads are discarded; pooler/classifier are freshly initialized identically at each seed. Both checkpoints use broad pretraining corpora: exact assignment overlap is unknown and was not searched. No additional downstream labeled data, external model API, test-dependent class balance or leaderboard tuning.

Checkpoint primary sources: [Qwen pinned model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/blob/{study.manifest["models"]["qwen"]["revision"]}/README.md), [Qwen training paper v3](https://arxiv.org/abs/2506.05176v3), [DeBERTa pinned model card](https://huggingface.co/microsoft/deberta-v3-base/blob/{study.manifest["models"]["deberta"]["revision"]}/README.md). Qwen's authors describe unsupervised and supervised pretraining stages, synthetic multilingual data and model merging; these are properties of the authorized frozen checkpoint, not extra downstream training data used in this project.

Owner permission for pretrained models is documented; independent competition-specific external-model and AI-assistance policy remains unverified. Official notebook contents still require sign-in, a direct authorized dataset download URL and official scoring-code parity are unavailable. Full Grok independent review was not supplied; semantic-category review claims are motivation rather than verified annotations.

## Main comparison (CV selection scores)

{md(subset, tablecols)}

Classical parameter counts average fitted coefficient/intercept counts over folds; neural counts include pooler/classifier. Ensemble averaging adds zero fitted parameters but still requires both trained parents. All configurations, including negative findings and seed repeats, are retained in `experiment_results.csv`. Embedding encoding is a one-time cost outside the linear-fit timing: see `cache/embeddings/*.json`. Encoder comparisons also differ in architecture and pretraining objectives, so improvement does not isolate parameter capacity alone. Ensemble combination timing excludes parent fits; both parent costs apply. Neural runtime includes stopping/refit training and inference, plus checkpoint management. Apple driver memory is sampled, not mislabeled as peak VRAM. CUDA peak memory is recorded only on CUDA. Original reference timings came from Phase2 CPU execution and are not matched hardware benchmarks.

## Backbone-matched adaptation ablation

{md(adaptation, ["config_id", "trainable_parameters", "mean_train_f1", "mean_cv_f1", "generalization_gap", "runtime_seconds"])}

The frozen control only received the registered short budget. A poor frozen-head score does not establish an optimized frozen representation ceiling. Partial/full differences reflect matched fixed optimization settings and internal epoch selection, not independently optimal learning rates. Culture conditioning expands each original text to five country-text sequences after splitting original groups; derived views are not independent samples. It uses identical full adaptation settings, but fivefold sequence expansion changes steps, tokens and compute; `neural_compute_comparison.csv`, `fold_metrics.csv` and `training_curves/` expose actual budgets. This is not a matched optimizer-step comparison, so any culture-conditioning gain is confounded with its larger training budget and cannot establish that the country input alone supplies the improvement.

## Research answers

"""
        + "\n\n".join(answers)
        + f"""

## Restricted nested procedure diagnostic

{nested_text}

## Historical 201-row holdout

{md(pd.DataFrame(hold), ["config_id", "historical_holdout_f1"]) if hold else "No final historical evaluation completed."}

These values cannot reopen selection. Supplied assignment hidden-test references: baseline-mbert0.6627 (public metadata describes ModernBERT-base), baseline-llm0.4400 and baseline-ones0.3333. They are separate evaluations. Owner-reported Phase1 CodaBench score0.658505219039076 lacks verified ID/link/screenshot. No new hidden-test score or upload is claimed. A local CV score above0.6627 cannot establish outperformance on the competition test.

## Diagnostics, negative findings and interpretation

`configurations/*.json` contains per-class precision/recall/F1, confusion counts, exact match, Hamming loss, confidence histograms, disagreement diversity and label-count/length/unanimity slices. `paired_diagnostics/` provides corrected/introduced/both-correct/both-wrong label transitions, culture breakdowns, fold deltas and descriptive uncertainty. Representative examples are selected by stable original row ID after evaluation, saved locally, never used for selection. Implicit toxicity, explicit hostility and lexical-shortcut categories lack independent manual annotations; no causal or semantic-recognition conclusion follows from slice scores alone. A disputed-only gain does not establish a better overall classifier.

The manifest forbids post-result backbone replacement, threshold tuning, new LR grids, hand-built cultural rules or expanded lexical searches. Absence of improvement is retained. Seed repeats test only the preregistered best neural architecture; no best-seed selection. Different hardware/software can change floating point results: deterministic algorithms are requested with warnings, not a promise of bitwise portability.

## Reproduction and deliverables

Use the separate Phase3 lock file and commands below from the repository root. Actual platform and version information: `environment.json`; dependency check and tests: `pip_check.log`, `tests_final.log`. Public checkpoint downloads are pinned, resumable and limited to weights/tokenizer/config. Set `PHASE3_CHECKPOINT_CACHE` to reuse an existing weight cache and `HF_HUB_OFFLINE=1` after download. Requires roughly2GB public checkpoint storage, plus one active optimizer/model checkpoint and embedding caches;24GiB shared memory was available locally. CUDA dispatch exists but has not been tested here. No paid compute was used.

```bash
python -m pip install -r requirements-phase3.lock.txt
python -m pytest -q
PYTHONPATH=src python -m toxicity.phase3 --stage all
```

Initialize a new study by retrieving public model metadata and running `scripts/research/init_phase3.py`; the current immutable manifest and exact split are authoritative for replay. `assignment3_phase3.ipynb` embeds code, tests, protocol and historical evidence, supports explicit manual data paths, and executes in an isolated reproduction directory. Its actual run status is separately logged; a cached verification must not be described as fresh retraining. Direct dataset download remains a documented manual authenticated-acquisition fallback. Student review, understanding and course-required assistance disclosure remain necessary. Final course template and competition evidence are outstanding.

Prior studies, examples and ZIPs remain byte-preserved. A separate Phase3 candidate is generated only when its registered export criterion holds; see `submission_verification.json`. The ZIP is reopened and checked for exactly one flat CSV, exact columns,1000unchanged test strings/order and five binary integers. No automatic upload.
"""
    )
    (study.output / "PHASE3_REPORT.md").write_text(text)
    handoff = """# Independent research handoff — Phase 3

No message or data were sent to another research agent. Read PHASE3_REPORT.md and source limitations first. Do not select configurations from qualitative examples or infer national stereotypes.

- Manifest and checkpoint revisions: experiment_manifest.json; sources/*_metadata.json and *_README.md.
- Full measured comparison: experiment_results.csv; folds: fold_metrics.csv; cultures: culture_metrics.csv.
- Controlled adaptation: adaptation_ablation.csv; all epoch curves: training_curves/; internal stopping splits: splits/.
- Aligned799-row OOF: predictions/<config_id>.npz (row_ids,group_ids,fold_ids,y_true,probabilities,predictions,config_id). References are in ../phase2/predictions/ with identical keys/alignment.
- Official metric and full diagnostics: configurations/<config_id>.json; reference records: references/.
- Paired transitions, descriptive group intervals and local examples: paired_diagnostics/*.json and *.examples.csv.
- All slices: slice_metrics.csv. Exact match/Hamming and prediction diversity: configuration diagnostics.
- Frozen final choice: model_selection.json. Historical comparison: historical_batch.json and holdout/*.json; these201rows are already inspected.
- Candidate ZIP checks: submission_verification.json if criterion met; test_predictions.npz contains inference only, never selection evidence.
- Actual environment/checks: environment.json, smoke_neural.json, tests_final.log, pip_check.log, execution_log.json, preservation verification.

Questions: does adaptation correct frozen errors; does conditioning preserve explicit hostility and improve disputed annotations; are lexical/semantic errors complementary? Implicit/nonliteral/shortcut categories have not been independently annotated. Use paired corrections and introduced errors, not selected success anecdotes. Distinguish all selection diagnostics from independent evidence. Seed repeats cover only the selected neural architecture. Full nested CV was not run. Do not use competition feedback for tuning.
"""
    (study.output / "GROK_HANDOFF.md").write_text(handoff)
    write_json(
        study.output / "preservation_verification.json", study.verify_preservation()
    )
    print("Report and measured tables written", flush=True)
