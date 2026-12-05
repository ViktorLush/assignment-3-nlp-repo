"""OOF diagnostics for binary decisions; generative confidence stays unavailable."""

import json
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    hamming_loss,
    precision_recall_fscore_support,
)

from ..data import CULTURES, binary_matrix
from ..metrics import evaluate
from ..utils import fingerprint, write_json
from .protocol import METHODS
from .study import aligned_predictions, read_signed, signed_record


def diagnostics(texts, labels, predictions, extra_slices=None):
    y = binary_matrix(labels)
    pred = binary_matrix(predictions, rows=len(y))
    positives = y.sum(1)
    chars = np.array([len(t) for t in texts])
    masks = {
        "unanimous": (positives == 0) | (positives == 5),
        "disputed": (positives > 0) & (positives < 5),
    }
    masks.update({f"positive_labels_{k}": positives == k for k in range(6)})
    masks.update(
        {
            f"characters_{low}_{high}": (chars >= low) & (chars < high)
            for low, high in ((0, 80), (80, 120), (120, 160), (160, 1000000))
        }
    )
    masks.update(extra_slices or {})
    per_class = {}
    for i, culture in enumerate(CULTURES):
        p, r, f, n = precision_recall_fscore_support(
            y[:, i], pred[:, i], labels=[0, 1], zero_division=0
        )
        per_class[culture] = dict(
            precision=p.tolist(),
            recall=r.tolist(),
            f1=f.tolist(),
            support=n.tolist(),
            confusion_matrix=confusion_matrix(
                y[:, i], pred[:, i], labels=[0, 1]
            ).tolist(),
        )
    return dict(
        pooled_oof=evaluate(y, pred),
        exact_match_accuracy=float(accuracy_score(y, pred)),
        hamming_loss=float(hamming_loss(y, pred)),
        per_class=per_class,
        slices={
            name: dict(
                rows=int(mask.sum()),
                metric=evaluate(y[mask], pred[mask]) if mask.any() else None,
                false_positive_labels=int(((pred[mask] == 1) & (y[mask] == 0)).sum()),
                negative_labels=int((y[mask] == 0).sum()),
            )
            for name, mask in masks.items()
        },
    )


def paired_analysis(y, candidate, baseline, groups, folds, *, resamples=1000):
    """Resample complete near-duplicate groups within fold, conditional on saved OOF."""
    rng = np.random.default_rng(42)
    blocks = [
        [
            np.flatnonzero((groups == g) & (folds == f))
            for g in np.unique(groups[folds == f])
        ]
        for f in np.unique(folds)
    ]
    deltas = []
    for _ in range(resamples):
        sample = np.concatenate(
            [
                group[int(j)]
                for group in blocks
                for j in rng.integers(0, len(group), len(group))
            ]
        )
        deltas.append(
            evaluate(y[sample], candidate[sample])["macro_f1"]
            - evaluate(y[sample], baseline[sample])["macro_f1"]
        )
    correct, prior = candidate == y, baseline == y
    transitions = {
        "corrected": correct & ~prior,
        "introduced": ~correct & prior,
        "shared_errors": ~correct & ~prior,
        "both_correct": correct & prior,
    }
    return dict(
        label_transitions={k: int(v.sum()) for k, v in transitions.items()},
        per_culture_transitions={
            c: {k: int(v[:, i].sum()) for k, v in transitions.items()}
            for i, c in enumerate(CULTURES)
        },
        pooled_delta=evaluate(y, candidate)["macro_f1"]
        - evaluate(y, baseline)["macro_f1"],
        descriptive_95_interval=np.quantile(deltas, [0.025, 0.975]).tolist(),
        resamples=resamples,
        caveat="Conditional on reused OOF after model selection. Overlapping training sets and multiple comparisons prevent independent significance claims.",
    )


def automatic_slices(study, method):
    kind, filename = (
        ("norms", "generated_norms.jsonl")
        if method == "cultural_norms"
        else ("frames", "generated_frames.jsonl")
    )
    path = study.output / method / filename
    if not path.exists():
        return {}, {}
    rows = {
        r["row_id"]: r["parsed"]
        for r in map(json.loads, path.read_text().splitlines())
        if r["status"] == "completed"
    }
    masks, summary = (
        {},
        dict(
            interpretation="Automatic hypotheses, not human-verified categories",
            representation=kind,
        ),
    )
    if kind == "norms":
        counts = Counter(
            d
            for i in study.ids
            if int(i) in rows
            for d in rows[int(i)]["relevant_social_dimensions"]
        )
        summary["social_dimension_counts"] = dict(counts.most_common())
        masks["model_norm_sensitive"] = np.array(
            [
                bool(rows.get(int(i), {}).get("potential_norm_conflicts"))
                for i in study.ids
            ]
        )
        masks["model_norm_ambiguous"] = np.array(
            ["missing:" in json.dumps(rows.get(int(i), {})).lower() for i in study.ids]
        )
        summary["country_mentions_for_manual_audit"] = [
            int(i)
            for i in study.ids
            if any(
                c.lower() in json.dumps(rows.get(int(i), {})).lower() for c in CULTURES
            )
        ]
        summary["unsupported_claims"] = (
            "Country mentions are review flags only; factual cultural support is not automatically verified."
        )
    else:
        counts = Counter(
            c
            for i in study.ids
            if int(i) in rows
            for c in rows[int(i)]["descriptive_categories"]
        )
        summary["category_counts"] = dict(counts)
        for c in counts:
            masks[f"model_{c}"] = np.array(
                [
                    c in rows.get(int(i), {}).get("descriptive_categories", [])
                    for i in study.ids
                ]
            )
    return masks, summary


def retrieval_analytics(folds):
    similarities, agreement, correct = [], [], []
    for fold in folds:
        for neighbors, prediction in zip(fold["neighbors"], fold["predictions"]):
            if not neighbors:
                continue
            votes = np.array([n["labels"] for n in neighbors]).mean(0)
            similarities.extend(n["similarity"] for n in neighbors)
            agreement.append(float(np.maximum(votes, 1 - votes).mean()))
            correct.append(prediction)
    return dict(
        similarity_quantiles=np.quantile(similarities, [0, 0.1, 0.5, 0.9, 1]).tolist()
        if similarities
        else [],
        mean_neighbor_label_agreement=float(np.mean(agreement)) if agreement else None,
        neighbor_agreement=agreement,
    )


def comparison_table(rows):
    cols = [
        "method",
        "config_id",
        "mean_cv_f1",
        "std_cv_f1",
        *CULTURES,
        "runtime_seconds",
        "status",
    ]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        lines.append(
            "| "
            + " | ".join(
                f"{r[c]:.4f}" if isinstance(r.get(c), float) else str(r.get(c, "—"))
                for c in cols
            )
            + " |"
        )
    return "\n".join(lines)


def report(study):
    rows, selected, status = [], {}, {}
    baseline = study.references["qwen_hybrid"]["predictions"]
    for name, ref in study.references.items():
        r = ref["record"]
        cultures = {
            c: float(np.mean([f["validation"]["per_culture"][c] for f in r["folds"]]))
            for c in CULTURES
        }
        rows.append(
            dict(
                method="prior:" + name,
                config_id=r["config_id"],
                mean_cv_f1=r["mean_cv_f1"],
                std_cv_f1=r["std_cv_f1"],
                runtime_seconds=r["runtime_seconds"],
                status="historical completed reference",
                **cultures,
            )
        )
    for method in METHODS:
        directory = study.output / method
        directory.mkdir(parents=True, exist_ok=True)
        extras, automatic = automatic_slices(study, method)
        write_json(directory / "automatic_category_audit.json", automatic)
        method_rows, fold_rows, culture_rows, neighbor_rows = [], [], [], []
        for cfg in [c for c in study.registry if c["method"] == method]:
            path = directory / f"configurations/{cfg['id']}.json"
            if not path.exists():
                partial = [
                    read_signed(p)
                    for p in (directory / f"folds/{cfg['id']}").glob("*.json")
                ]
                row = dict(
                    method=method,
                    config_id=cfg["id"],
                    status="failed/incomplete" if partial else "not_executed",
                    folds_completed=sum(r["status"] == "completed" for r in partial),
                )
                rows.append(row)
                method_rows.append(row)
                continue
            r = read_signed(path)
            pred_path = directory / f"predictions/{cfg['id']}.npz"
            pred = aligned_predictions(
                pred_path, study.ids, study.folds, study.groups, study.y
            )
            folds = [
                read_signed(directory / f"folds/{cfg['id']}/{f}.json") for f in range(5)
            ]
            diag = diagnostics(study.texts, study.y, pred, extras)
            pairing_key = fingerprint(
                dict(
                    pred=pred.tolist(),
                    baseline=baseline.tolist(),
                    groups=study.groups.tolist(),
                    folds=study.folds.tolist(),
                    truth=study.y.tolist(),
                    resamples=study.config["bootstrap_resamples"],
                )
            )
            previous = directory / f"diagnostics/{cfg['id']}.json"
            cached = read_signed(previous) if previous.exists() else {}
            diag["paired_qwen_hybrid"] = (
                cached["paired_qwen_hybrid"]
                if cached.get("pairing_key") == pairing_key
                else paired_analysis(
                    study.y,
                    pred,
                    baseline,
                    study.groups,
                    study.folds,
                    resamples=study.config["bootstrap_resamples"],
                )
            )
            diag["pairing_key"] = pairing_key
            diag["retrieval"] = retrieval_analytics(folds)
            agreement_rows = []
            for fold in folds:
                fold_rows.append(
                    dict(
                        config_id=cfg["id"],
                        fold_id=fold["fold"],
                        macro_f1=fold["validation"]["macro_f1"],
                        runtime_seconds=fold["runtime_seconds"],
                    )
                )
                for c in CULTURES:
                    culture_rows.append(
                        dict(
                            config_id=cfg["id"],
                            fold_id=fold["fold"],
                            culture=c,
                            macro_f1=fold["validation"]["per_culture"][c],
                        )
                    )
                for i, neighbors, prediction in zip(
                    fold["row_ids"], fold["neighbors"], fold["predictions"]
                ):
                    neighbor_rows.append(
                        dict(
                            config_id=cfg["id"],
                            fold_id=fold["fold"],
                            row_id=i,
                            neighbors=neighbors,
                        )
                    )
                    if neighbors:
                        fraction = np.array([n["labels"] for n in neighbors]).mean(0)
                        agreement_rows.append(
                            dict(
                                row_id=i,
                                neighbor_agreement=float(
                                    np.maximum(fraction, 1 - fraction).mean()
                                ),
                                label_accuracy=float(
                                    (np.array(prediction) == study.all_y[i]).mean()
                                ),
                            )
                        )
            if agreement_rows:
                a = pd.DataFrame(agreement_rows)
                a.to_csv(
                    directory / f"predictions/{cfg['id']}.neighbor_agreement.csv",
                    index=False,
                )
                corr = (
                    a.neighbor_agreement.corr(a.label_accuracy)
                    if a.neighbor_agreement.std() > 0 and a.label_accuracy.std() > 0
                    else None
                )
                diag["retrieval"]["agreement_accuracy_pearson"] = corr
            signed_record(directory / f"diagnostics/{cfg['id']}.json", diag)
            error = pd.DataFrame(
                dict(
                    row_id=study.ids,
                    fold_id=study.folds,
                    text=study.texts,
                    truth=[json.dumps(x.tolist()) for x in study.y],
                    prediction=[json.dumps(x.tolist()) for x in pred],
                    baseline_prediction=[json.dumps(x.tolist()) for x in baseline],
                )
            )
            right, prior = pred == study.y, baseline == study.y
            for label, mask in {
                "corrected_labels": right & ~prior,
                "introduced_errors": ~right & prior,
                "shared_errors": ~right & ~prior,
                "both_correct_labels": right & prior,
            }.items():
                error[label] = mask.sum(1)
            error["row_outcome"] = np.where(
                right.all(1),
                np.where(prior.all(1), "both_correct", "corrected"),
                np.where(prior.all(1), "introduced", "shared_errors"),
            )
            error.to_csv(directory / f"predictions/{cfg['id']}.errors.csv", index=False)
            row = dict(
                method=method,
                config_id=cfg["id"],
                mean_cv_f1=r["mean_cv_f1"],
                std_cv_f1=r["std_cv_f1"],
                runtime_seconds=r["runtime_seconds"],
                status=r["status"],
                **r["per_culture"],
            )
            rows.append(row)
            method_rows.append(row)
        pd.DataFrame(fold_rows).to_csv(directory / "fold_metrics.csv", index=False)
        pd.DataFrame(culture_rows).to_csv(
            directory / "culture_metrics.csv", index=False
        )
        with (directory / "retrieved_neighbors.jsonl").open("w") as stream:
            for row in neighbor_rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        completed = all(r["status"] == "fully_evaluated" for r in method_rows)
        status[method] = "completed" if completed else "incomplete or not executed"
        if completed:
            decision = study.select(method)
            selected[method] = decision
            identifier = decision["config"]["id"]
            import shutil

            for source, target in (
                (f"predictions/{identifier}.npz", "oof_predictions.npz"),
                (f"predictions/{identifier}.csv", "oof_predictions.csv"),
                (f"predictions/{identifier}.errors.csv", "error_analysis.csv"),
            ):
                shutil.copyfile(directory / source, directory / target)
            candidate_status = (
                "CV selection score exceeds current baseline"
                if decision["mean_cv_f1"] > decision["baseline_cv_f1"]
                else "underperforms current baseline by CV selection score"
            )
        else:
            candidate_status = "No selection or submission until all registered configurations complete."
        text = (
            f"# {method}\n\nStatus: {status[method]}. {candidate_status}\n\n"
            + comparison_table(method_rows)
        )
        text += "\n\nMean of five fold scores; SD uses ddof=1. These are selection scores on reused folds.\n"
        text += "Binary LLM decisions have no confidence probabilities. Neighbor fractions are uncalibrated scores. Runtime includes uncached work, loads and inference; shared cache reuse makes configuration timings order-dependent. See generation batch records and environment.json.\n"
        text += "Automatic categories and explanations are hypotheses requiring manual review; no country-level or causal conclusions follow. Inspect error_analysis.csv and automatic_category_audit.json, including ambiguous/benign cases and unsupported cultural claims.\n"
        (directory / "report.md").write_text(text)
    pd.DataFrame(rows).to_csv(study.output / "all_runs_summary.csv", index=False)
    lookup = {r["config_id"]: r for r in rows if "mean_cv_f1" in r}
    comparisons = []
    qwen_id = study.references.get("qwen", study.references["qwen_hybrid"])["record"][
        "config_id"
    ]
    for parent, child in [
        ("R1-D", "R1-E"),
        ("R1-E", "R2-C"),
        ("R1-E", "R3-C"),
        (qwen_id, "R2-A"),
        (qwen_id, "R2-B"),
        (qwen_id, "R3-A"),
        (qwen_id, "R3-B"),
    ]:
        if parent in lookup and child in lookup:
            comparisons.append(
                dict(
                    parent=parent,
                    child=child,
                    mean_fold_delta=lookup[child]["mean_cv_f1"]
                    - lookup[parent]["mean_cv_f1"],
                    estimate_role="controlled contrast on reused selection folds",
                )
            )
    write_json(study.output / "controlled_comparisons.json", comparisons)
    base_score = study.references["qwen_hybrid"]["record"]["mean_cv_f1"]
    ranked = [(base_score, "existing_qwen_hybrid")] + [
        (s["mean_cv_f1"], m) for m, s in selected.items()
    ]
    winner = max(ranked, key=lambda x: x[0])
    write_json(
        study.output / "global_selection.json",
        dict(
            recommended_by_cv=winner[1],
            mean_cv_f1=winner[0],
            completed_methods=list(selected),
            method_status=status,
            selection_rule="Maximum mean fold F1 across baseline and all completed methods; exact ties keep baseline then registered method/configuration order. No successive filtering.",
            limitation="Conditional recommendation on reused selection folds; hidden-test improvement is unknown. Incomplete methods are excluded explicitly.",
        ),
    )
    text = "# Phase 4 comparison\n\n" + comparison_table(rows)
    text += f"\n\nRecommended by available CV selection scores: {winner[1]}. This is not a hidden-test result.\n"
    text += "All new metrics remain unavailable until executed. Original TF-IDF/MiniLM/Qwen/DeBERTa references were measured on earlier hardware. The 201-row historical holdout is not independently evaluated. Full nested LLM selection is deferred because it multiplies generation cost; optional restricted nested kNN evaluation covers only the six kNN choices. No independent estimate for overall architecture selection is claimed.\n"
    text += "Paired intervals resample complete groups within fold and describe saved OOF only; they do not adjust for selection or multiple comparisons. Every valid completed method gets an experimental ZIP even if it loses to the baseline. Failed methods cannot export. No automatic uploads.\n"
    text += "Direct parent comparisons are in controlled_comparisons.json: random vs retrieval5, retrieval5 vs each reasoning addition, and Qwen C1 vs each representation classifier.\n"
    text += "Separate hidden-test context: supplied assignment baseline-mbert=0.6627 (public metadata describes ModernBERT-base), baseline-llm=0.4400 and baseline-ones=0.3333. Owner-reported original submission=0.658505219039076 has no verified submission ID/link here. These are not Phase4 CV results or tuning signals. Earlier restricted frozen-family nested selection=0.6776 estimates a different restricted procedure.\n"
    nested = study.output / "retrieval/nested_knn/result.json"
    if nested.exists():
        nested_result = read_signed(nested)
        text += f"Restricted nested kNN procedure: mean outer F1 {nested_result['mean_outer_f1']:.6f}, fold SD {nested_result['std_outer_f1']:.6f}. Scope is only the six kNN choices; this cannot establish independent performance of LLM, norms or pragmatics.\n"
    (study.output / "comparison_report.md").write_text(text)
    (study.output / "GROK_HANDOFF.md").write_text(
        "# Independent Phase 4 analysis\n\nRead experiment_manifest.json, comparison_report.md and global_selection.json first.\n"
        "- Shared folds: cv_splits.npz; baseline source records/predictions: references/*/.\n"
        "- Each method: configurations/*.json, folds/*/*.json, diagnostics/*.json, fold_metrics.csv, culture_metrics.csv.\n"
        "- Aligned original row IDs/texts/truth: predictions/*.csv and *.npz; selected aliases: oof_predictions.*.\n"
        "- Error transitions and examples: predictions/*.errors.csv, selected error_analysis.csv.\n"
        "- Retrieval: retrieved_neighbors.jsonl and predictions/*.neighbor_agreement.csv.\n"
        "- Norm/frame generations: generated_norms.jsonl / generated_frames.jsonl; automatic_category_audit.json. Categories are unverified hypotheses.\n"
        "- Exact prompts: each method/prompts/spec.json; raw generation attempts/retries: cache/label_free and cache/predictions.\n"
        "- Frozen per-method choices: selected_config.json; inference provenance: test_inference.json; ZIP round trip: submission_verification.json.\n"
        "- Failure tracebacks/cache hits/runtime: each method/execution.log; hardware: environment.json; dependency freeze: dependencies.txt.\n"
        "Compare random/retrieval, k sensitivity, corrected/new/shared errors, norm ambiguity, pragmatic indirect/benign slices. Inspect unsupported interpretations manually. No external analysis agent was contacted.\n"
    )
    completed_rows = [r for r in rows if "mean_cv_f1" in r]
    if completed_rows:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plots = study.output / "plots"
        plots.mkdir(exist_ok=True)
        fig, ax = plt.subplots(figsize=(11, max(4, len(completed_rows) * 0.32)))
        ax.barh(
            [r["config_id"] for r in completed_rows],
            [r["mean_cv_f1"] for r in completed_rows],
            xerr=[r["std_cv_f1"] for r in completed_rows],
            capsize=2,
        )
        ax.set(
            xlim=(0, 1),
            xlabel="Mean grouped-CV F1; error bars = fold SD, not significance",
        )
        fig.tight_layout()
        fig.savefig(plots / "cv_comparison.png", dpi=140)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, max(4, len(completed_rows) * 0.32)))
        heat = ax.imshow(
            [[r[c] for c in CULTURES] for r in completed_rows],
            vmin=0,
            vmax=1,
            aspect="auto",
        )
        ax.set_xticks(range(5), CULTURES)
        ax.set_yticks(
            range(len(completed_rows)), [r["config_id"] for r in completed_rows]
        )
        fig.colorbar(heat, ax=ax, label="Mean fold binary class-macro F1")
        fig.tight_layout()
        fig.savefig(plots / "culture_f1.png", dpi=140)
        plt.close(fig)
        knn = [
            r for r in completed_rows if r["config_id"].startswith(("R1-A-k", "R1-B-k"))
        ]
        if knn:
            fig, ax = plt.subplots(figsize=(6, 4))
            for prefix in ("R1-A-k", "R1-B-k"):
                subset = sorted(
                    [r for r in knn if r["config_id"].startswith(prefix)],
                    key=lambda r: int(r["config_id"].split("-k")[-1]),
                )
                if subset:
                    ax.plot(
                        [int(r["config_id"].split("-k")[-1]) for r in subset],
                        [r["mean_cv_f1"] for r in subset],
                        marker="o",
                        label=prefix[:-2],
                    )
            ax.set(xlabel="Neighbors", ylabel="Mean fold F1 (selection score)")
            ax.legend()
            fig.tight_layout()
            fig.savefig(plots / "neighbor_count.png", dpi=140)
            plt.close(fig)
    return rows


def bundle(output):
    """Exclude weights/embedding arrays; include raw JSON attempts and all inference evidence."""
    output = Path(output)
    archive = output / "phase4_artifacts.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as z:
        for path in sorted(output.rglob("*")):
            if not path.is_file() or path == archive or path.suffix == ".tmp":
                continue
            relative = path.relative_to(output)
            if "sources" in relative.parts:
                continue
            if (
                "checkpoints" in relative.parts
                or "hf-cache" in relative.parts
                or path.suffix in (".safetensors", ".pt", ".pth", ".bin")
                or ("cache" in relative.parts and "embeddings" in relative.parts)
            ):
                continue
            z.write(path, str(relative))
    return archive
