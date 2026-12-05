"""Register Phase 3 before fitting; preserve all earlier research artifacts."""

import json
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from toxicity.data import CULTURES, sha256
from toxicity.utils import write_json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/phase3"


def main():
    import psutil
    import torch
    import transformers

    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "experiment_manifest.json").exists():
        print("Existing immutable registration retained")
        return
    specs = {}
    for key, mid in [
        ("qwen", "Qwen/Qwen3-Embedding-0.6B"),
        ("deberta", "microsoft/deberta-v3-base"),
    ]:
        meta = json.loads((OUT / f"sources/{key}_metadata.json").read_text())
        specs[key] = {
            "model_id": mid,
            "revision": meta["sha"],
            "license": meta["cardData"]["license"],
        }
    manifest = {
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": 42,
        "cultures": CULTURES,
        "data_sha256": sha256(ROOT / "data/public_data/train.csv"),
        "split_sha256": sha256(ROOT / "artifacts/phase2/cv_splits.npz"),
        "protocol": "Existing five grouped multilabel folds over 799 fitting texts; all scores are selection diagnostics. Historical 201 rows excluded until final selection. No test tuning.",
        "nested_cv": "Full nested backbone/architecture selection is not budgeted: >=5x neural cost on one shared-memory Apple GPU. Small fixed search instead; no unbiased procedure-performance claim.",
        "models": specs,
        "C_grid": [0.03, 0.1, 0.3, 1.0, 3.0],
        "EXP-08": {
            "hypothesis": "A stronger frozen encoder improves overall classification",
            "parent": "MiniLM C=0.3 and original TF-IDF",
            "changed": "encoder only at C=1; C sensitivity separately",
            "pooling": "last nonpadding token; L2 unit norm",
            "padding_side": "left",
            "instruction": None,
            "max_length": 128,
            "batch_size": 8,
            "dtype": "float32",
        },
        "EXP-09": {
            "hypothesis": "Lexical and frozen semantic blocks complement each other",
            "parent": "EXP-08",
            "lexical": "Original word+character features, unchanged; normalize complete concatenated lexical block to L2=1",
            "weights": [0.5, 1.0, 2.0],
            "normalization": "Unit lexical block plus unit semantic block times alpha; sparse hstack; no final joint normalization",
            "C_grid": [0.03, 0.1, 0.3, 1.0, 3.0],
        },
        "neural": {
            "backbone": "deberta",
            "head": "Official DebertaV2 sequence classification ContextPooler + dropout + linear; five logits, or one for pairs; BCEWithLogitsLoss explicit in both cases",
            "adaptations": ["frozen", "last2", "full"],
            "encoder_lr": 2e-5,
            "head_lr": 1e-4,
            "max_epochs": 5,
            "micro_batch_size": 4,
            "effective_batch_size": 16,
            "weight_decay": 0.01,
            "warmup_ratio": 0.1,
            "gradient_clip_norm": 1.0,
            "threshold": 0.5,
            "max_length": 128,
            "precision": "float32; no mixed precision",
            "optimizer": "AdamW; no decay for bias/LayerNorm",
            "stopping": "For each outer fitting partition, grouped multilabel five-way split seed42; fold0 is stopping subset. Choose epoch with lowest stopping BCE, ties earliest. Reinitialize from checkpoint and train all outer fitting rows for that many epochs. Outer validation never monitored during training. Final refit uses rounded median of selected fold epochs.",
            "train_mode": "Standard model.train dropout on all layers in every adaptation; frozen means no parameter updates, not deterministic frozen representations. Same pooling/head/dropout settings across comparisons.",
            "seeds": [42],
            "seed_repeats": "After all seed42 standalone runs, repeat global best neural architecture seeds123,2026 only if measured projected extra runtime <=60 minutes; seed42 remains selection and primary comparison, report all repeats with no best-seed selection.",
            "local_budget": "Benchmark before full training. If projected EXP10A/B/C combined >4 hours or memory/device incompatibility blocks execution, preserve completed work and provide identical CUDA-ready workflow. No fold reduction or backbone performance search.",
            "checkpoint": "One resumable per-epoch checkpoint per active fit; retain completed fold predictions/configuration/curves and selected model fingerprint, remove transient optimizer/model states after completion.",
        },
        "EXP-10A": {
            "parent": "same pretrained DeBERTa, new head seed42",
            "changed": "freeze entire encoder; train pooler and classifier",
        },
        "EXP-10B": {
            "parent": "EXP-10A architecture, fresh pretrained initialization",
            "changed": "unfreeze exactly final two encoder layers, plus pooler and classifier",
        },
        "EXP-10C": {
            "parent": "EXP-10B architecture, fresh pretrained initialization",
            "changed": "unfreeze full encoder; identical learning rates and budget; no LR search",
        },
        "EXP-11": {
            "parent": "Full five-output DeBERTa EXP-10C",
            "adaptation": "full",
            "format": 'tokenizer(text="Culture: {country}", text_pair=raw_text); no stereotype descriptions',
            "changed": "one shared logit and five original-text views; groups split before expansion",
            "max_projected_local_minutes": 90,
        },
        "EXP-12": {
            "parent": "Highest mean-CV task-adapted seed42 neural config among last2/full/culture; original fixed lexical baseline",
            "weights": [0.5],
            "threshold": 0.5,
            "rule": "Only fixed equal-weight average; no weight optimization or stacker. Freeze standalone results first. OOF combination remains selection diagnostic.",
        },
        "selection": {
            "primary": "Highest mean five-fold overall Macro F1 across original baseline, previous fixed MiniLM C0.3, previous selected hybrid, and ALL completed registered Phase3 seed42 configs; no family simplification",
            "tolerance": 0.0,
            "tie_rule": "Only exact-score ties prefer original, frozen encoder, hybrid, frozen neural, last2, full, culture, ensemble; then lexicographic ID",
            "report_maximum": True,
            "complexity_rule_applied_times": 1,
        },
        "export": {
            "rule": "Different selected config with mean CV delta >=0.005 over original, improvement in >=4/5 paired folds, and lower endpoint of descriptive 1000 group bootstrap pooled delta interval >0. Does not establish independent statistical significance. Freeze before historical holdout. Otherwise no Phase3 candidate ZIP.",
            "filename": "artifacts/submission_phase3.zip",
        },
        "source_limitations": [
            "Owner authorizes pretrained models, only official supervised data. Competition-specific external-model and AI-assistance rules still unverified.",
            "Official notebook sign-in shell only; authorized direct data URL and official scoring-code parity unavailable.",
            "Grok full independent review absent; supplied review claims treated as motivation only.",
            "Pretraining uses broad public corpora; exact assignment-text overlap unknown and not searched.",
            "Earlier results and data influenced hypotheses; no untouched validation or unbiased significance claim.",
        ],
    }
    write_json(OUT / "experiment_manifest.json", manifest)
    shutil.copyfile(ROOT / "artifacts/phase2/cv_splits.npz", OUT / "cv_splits.npz")
    protected = {}
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if any(
            x in rel.parts
            for x in (
                ".venv",
                ".cache",
                "__pycache__",
                ".pytest_cache",
                "cache",
                ".git",
            )
        ) or str(rel).startswith(
            (
                "artifacts/phase3/",
                "src/toxicity/phase3",
                "tests/test_phase3",
                "scripts/init_phase3",
            )
        ):
            continue
        protected[str(rel)] = sha256(p)
    write_json(OUT / "preservation_hashes.json", protected)
    write_json(
        OUT / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "ram_total_bytes": psutil.virtual_memory().total,
            "ram_available_bytes": psutil.virtual_memory().available,
            "disk_free_bytes": shutil.disk_usage(ROOT).free,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.cuda.is_available(),
            "mps": torch.backends.mps.is_available(),
            "gpu": "Apple M5 Pro, 20 GPU cores, 24 GiB shared system memory; no separate VRAM",
            "device": "mps"
            if torch.backends.mps.is_available()
            else "cuda"
            if torch.cuda.is_available()
            else "cpu",
            "network": "Public cards and pinned metadata retrieved successfully before weights",
            "permission": "MPS unavailable inside sandbox; confirmed available in authorized escalated subprocess",
        },
    )
    print(
        "Registered",
        sha256(OUT / "experiment_manifest.json"),
        "protected",
        len(protected),
        "files",
    )


if __name__ == "__main__":
    main()
