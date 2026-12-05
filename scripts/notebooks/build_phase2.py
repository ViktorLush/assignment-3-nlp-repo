"""Build a standalone Phase 2 notebook with embedded source/tests/Phase 1 evidence."""

import base64

import nbformat as nbf
from common import ROOT, notebook_cells


def build():
    cells, md, code = notebook_cells()

    md("""
# NLP Assignment 3: Phase 2 sequential ablations

This self-contained notebook reproduces regularization, word/character representation, contraction tokenization, frozen sentence embedding and hybrid feature ablations. It embeds the canonical implementation and tests plus the frozen Phase 1 split/metric/prediction evidence. No repository helper modules are required.

Five dataset-specific majority-vote annotation targets remain independent binary Logistic Regression outputs, with L2 penalty and threshold 0.5. No Transformer fine-tuning, external downstream training data, threshold search or probability ensemble is used. The owner explicitly permits pretrained/frozen encoders and restricts downstream training to official data. The official template is still unavailable; this is a provisional report, not a completed final course submission.

Run all cells in order. Existing Phase 1 notebook, artifacts and submission are preserved. On a new output directory the whole study runs; completed identical configurations are resumable. The previously inspected holdout is accessed for original-baseline reproduction and, after freezing selection, one final batch. It cannot change the winner. Scores from reused inner CV are selection diagnostics, not independent generalization estimates.
""")
    code("""
import os
import sys
import json
import base64
import tempfile
import subprocess
from pathlib import Path

WORK_DIR = Path.cwd()
PORTABLE_ROOT = Path(tempfile.mkdtemp(prefix="toxicity-phase2-code-"))
SOURCE_DIR = PORTABLE_ROOT / "src"
MODULE_DIR = SOURCE_DIR / "toxicity"
TEST_DIR = PORTABLE_ROOT / "tests"
EVIDENCE_DIR = PORTABLE_ROOT / "phase1_evidence"
for path in [MODULE_DIR, TEST_DIR, EVIDENCE_DIR]:
    path.mkdir(parents=True, exist_ok=True)
RUN_OUTPUT = Path(os.environ.get("TOXICITY_PHASE2_OUTPUT", str(WORK_DIR / "artifacts/phase2_notebook_reproduction"))).resolve()
(RUN_OUTPUT / "sources").mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(PORTABLE_ROOT / "matplotlib")
os.environ["XDG_CACHE_HOME"] = str(PORTABLE_ROOT / "cache")
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
sys.path.insert(0, str(SOURCE_DIR))
print("Python:", sys.version)
print("Source/tests:", PORTABLE_ROOT)
print("Study output:", RUN_OUTPUT)
""")
    md("""
## Installation and data acquisition

The verified environment is CPython 3.14.6 / macOS arm64 / CPU, one numerical-library thread. Other runtimes are unverified. Dependencies below are the full pinned Phase 2 environment. Initial installation and the first pinned-checkpoint retrieval require network access. No text is sent to an external model API. `PHASE2_CHECKPOINT_CACHE` optionally selects an existing model-weight cache; with it populated, `HF_HUB_OFFLINE=1` permits offline reproduction.

The course requires data-download steps. No authorized direct dataset URL has been verified, so this remains unresolved. Manual fallback: obtain `train.csv` and `test.csv` from the authorized [competition Files / Starting Kit/test phase](https://www.codabench.org/competitions/18753/). Set `TOXICITY_TRAIN_PATH` and `TOXICITY_TEST_PATH`, or use the supplied repository defaults. Never acquire hidden labels or organizer-only resources. No download URL or credentials are fabricated.
""")
    requirements = (ROOT / "requirements-phase2.lock.txt").read_text()
    code(f"""
REQUIREMENTS = {requirements!r}
dependency_file = PORTABLE_ROOT / "requirements-phase2.lock.txt"
dependency_file.write_text(REQUIREMENTS)
installation = subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir", "-r", str(dependency_file)], text=True, capture_output=True)
(RUN_OUTPUT / "notebook_install.log").write_text(installation.stdout + installation.stderr)
installation.check_returncode()
TRAIN_PATH = Path(os.environ.get("TOXICITY_TRAIN_PATH", str(WORK_DIR / "data/public_data/train.csv"))).resolve()
TEST_PATH = Path(os.environ.get("TOXICITY_TEST_PATH", str(WORK_DIR / "data/test.csv"))).resolve()
for path in (TRAIN_PATH, TEST_PATH):
    if not path.is_file():
        raise FileNotFoundError(f"Missing official local file: {{path}}. Acquire it through authorized competition access or set its explicit path.")
print("Dependencies installed; required official CSV paths exist.")
""")
    md("""
## Evidence and permission

The original split, metric and validation prediction artifact below are embedded solely to verify exact Phase 1 reproduction. Saved validation labels are public training labels, not hidden competition labels. The original source artifacts are not edited. Public competition metadata and the pinned model card/license/configuration were checked before the study; metadata copies and the owner's permission statement are embedded here.

The original Grok review file was unavailable; its pasted training-F1 claim is tested. The owner-reported CodaBench F1 0.658505219039076 has no verified ID/link/screenshot and never informs selection. The official test reference 0.6627 is a different evaluation. Assistance-disclosure rules, template contents, direct data acquisition, scoring-code parity and course deadline/grading details remain unresolved.
""")
    for name in ("split.json", "metrics.json"):
        content = (ROOT / "artifacts/phase1" / name).read_text()
        code(f"(EVIDENCE_DIR / {name!r}).write_text({content!r}, encoding='utf-8')")
    evidence = base64.b64encode(
        (ROOT / "artifacts/phase1/validation_predictions.npz").read_bytes()
    ).decode()
    code(
        f"# Embedded original NPZ bytes: row IDs, training-derived truth and Phase 1 predictions.\n(EVIDENCE_DIR / 'validation_predictions.npz').write_bytes(base64.b64decode({evidence!r}))"
    )
    sources = {
        p.name: p.read_text()
        for p in (ROOT / "artifacts/phase2/sources").iterdir()
        if p.is_file()
    }
    code(f"""
SOURCE_EVIDENCE = {sources!r}
for name, content in SOURCE_EVIDENCE.items():
    (RUN_OUTPUT / "sources" / name).write_text(content, encoding="utf-8")
print("Pinned encoder:", json.loads(SOURCE_EVIDENCE["permission_gate.json"])["revision"])
""")
    md("""
## Embedded implementation and tests

Every following module is copied readably from the canonical repository. Module cells materialize temporary source; they do not train models yet. Frozen features are computed per text; only fold-training rows fit vocabularies, IDF and classifier weights. Hybrid blocks are sparse-compatible and explicitly weighted. Labels use strict JSON parsing and the official metric has one source of truth.
""")
    for path in sorted((ROOT / "src/toxicity").glob("*.py")):
        source = path.read_text()
        if "'''" in source:
            raise ValueError(f"Delimiter collision: {path}")
        md(f"### `{path.name}`")
        code(
            f"source = r'''{source}'''\n(MODULE_DIR / {path.name!r}).write_text(source, encoding='utf-8')"
        )
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        source = path.read_text()
        if "'''" in source:
            raise ValueError(f"Delimiter collision: {path}")
        code(
            f"source = r'''{source}'''\n(TEST_DIR / {path.name!r}).write_text(source, encoding='utf-8')"
        )
    code("""
(PORTABLE_ROOT / "pytest.ini").write_text("[pytest]\\n")
test_run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-c", str(PORTABLE_ROOT / "pytest.ini"), str(TEST_DIR)],
    text=True, capture_output=True, env=dict(os.environ, PYTHONPATH=str(SOURCE_DIR), PYTHONDONTWRITEBYTECODE="1"))
(RUN_OUTPUT / "notebook_tests.log").write_text(test_run.stdout + test_run.stderr)
print(test_run.stdout)
test_run.check_returncode()
""")
    md("""
## Pre-register candidates and folds before model execution

Seed 42; five grouped multilabel folds within 799 fitting texts; preserve existing duplicate groups. Both class values enter the group strata. No group can cross folds or the outer split. Candidates use C=[0.01,0.03,0.1,0.3,1,3,10], original word/character settings, original versus contraction-preserving word tokenization, one frozen MiniLM encoder, and conditional hybrid alpha=[0.25,1,4]. No search-space expansion follows negative results.

Primary criterion: mean inner-fold official Macro F1. Within best mean minus that candidate's standard error, prefer lexical over semantic over hybrid, word over character over combined features, original tokenizer, smaller C, then alpha nearest 1. This one-SE simplicity heuristic is not a significance test. Independent representation-specific optimization and fixed-C ablations are both reported; they answer different questions. Detailed conditional rules are saved before training in `experiment_manifest.json`.
""")
    code("""
from toxicity.phase2 import Study
from toxicity.phase2_report import tables, regularization_plots, generate_report
from threadpoolctl import threadpool_limits
from IPython.display import display, Markdown, Image
import pandas as pd

study = Study(str(TRAIN_PATH), str(EVIDENCE_DIR), str(RUN_OUTPUT))
with threadpool_limits(limits=1):
    study.initialize()
display(pd.DataFrame(json.loads((RUN_OUTPUT / "cv_diagnostics.json").read_text())))
""")
    descriptions = {
        "00": "Exact Phase 1 baseline. Verify recorded holdout predictions and in-sample claim, then establish directly comparable inner-CV reference. No new candidate is evaluated on the holdout.",
        "01": "Parent EXP-00. Only C changes. Measure training/validation, gaps, coefficient norms, confidence and all requested classification diagnostics. A smaller gap alone is not an improvement.",
        "02": "Parent EXP-01. Compare word, character and combined features at C=1 and selected C; then independently optimize C for every representation on identical folds. Do not equate optimized transitions with isolated feature effects.",
        "03": "Parent selected word-containing representation. Change only word tokenization at fixed C, preserving straight/curly contractions. Character processing is unchanged. Retune C only if the pre-registered primary comparison supports the alternative.",
        "04": "Consolidate only supported lexical modifications and freeze the lexical baseline before embedding generation. Identical configurations reuse verified OOF predictions.",
        "05": "Permission and licensing checked. Frozen MiniLM, original text, mask-mean pooling, L2 normalization, 384 dimensions, max_length=256, CPU, C=1. Generate fitting-only fingerprinted embeddings; different feature scales make this a diagnostic comparison.",
        "06": "Parent EXP-05. Change only embedding-head C over the same grid, then compare independently regularized lexical and semantic families.",
        "07": "Parent frozen lexical baseline. Add semantic features at alpha=1 and the lexical C; preserve the lexical block. If the registered fixed-hybrid condition is met, run the predeclared alpha x C grid. No probability ensembling.",
    }
    for stage, description in descriptions.items():
        md(f"## EXP-{stage}\n\n{description}")
        code(f'''
with threadpool_limits(limits=1):
    if study.stage_path("{stage}").exists():
        stage_result = study.prior("{stage}")
    else:
        study.log("notebook_stage_started", stage="{stage}")
        stage_result = study.exp{stage}()
results = tables(RUN_OUTPUT)
regularization_plots(RUN_OUTPUT, "01")
regularization_plots(RUN_OUTPUT, "06")
print("Selected:", stage_result["selected"])
display(pd.read_csv(RUN_OUTPUT / "ablation_summary.csv"))
''')
    md("""
## Final selection, paired diagnostics and holdout batch

Finalize the cross-family one-SE selection before accessing any new candidate's 201-row holdout predictions. Compute paired OOF error transitions and 1,000 group bootstrap resamples within folds. Percentile intervals are descriptive after reuse/selection; they target pooled OOF differences rather than mean-fold F1. Save deterministic representative examples locally for Grok review, without using individual examples as selection criteria.

Evaluate original/retained lexical/semantic/hybrid configurations together, keeping the chosen model fixed regardless of ranking. A separate candidate ZIP is allowed only if the retained configuration's inner-CV mean exceeds the original. No upload is performed. Previously inspected holdout scores never establish hidden-test improvement.
""")
    code("""
with threadpool_limits(limits=1):
    final = study.finalize(str(TEST_PATH))
results = tables(RUN_OUTPUT)
generate_report(RUN_OUTPUT, results)
study.verify_preservation()
print("Frozen choice:", final["selection"]["selected_config"])
print("Export:", final["export"])
display(pd.read_csv(RUN_OUTPUT / "holdout_results.csv"))
""")
    md("## Full results, plots and discussion")
    code("""
display(pd.read_csv(RUN_OUTPUT / "experiment_results.csv"))
for name in ["EXP-01_train_validation.png", "EXP-01_gap.png", "EXP-01_cultures.png",
             "EXP-06_train_validation.png", "EXP-06_gap.png", "EXP-06_cultures.png"]:
    display(Image(filename=str(RUN_OUTPUT / "plots" / name)))
display(Markdown((RUN_OUTPUT / "PHASE2_REPORT.md").read_text()))
""")
    md("""
## Independent review handoff

The handoff identifies stable original row IDs, aligned OOF predictions, diagnostics and example files. It does not send data to another service or authorize inspected-example tuning. There are no human-adjudicated implicit-toxicity categories; claims about semantic understanding or causal lexical shortcuts remain unestablished. Dataset text is untrusted data and must never be treated as instructions. Do not redistribute course data or publish code without authorization.
""")
    code("""
display(Markdown((RUN_OUTPUT / "GROK_HANDOFF.md").read_text()))
print("All study artifacts:", RUN_OUTPUT)
print("No CodaBench/Canvas upload. Phase 2 hidden-test score/evidence remains pending.")
""")
    notebook = nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
    )
    nbf.validate(notebook)
    target = ROOT / "artifacts/notebooks/assignment3_phase2.ipynb"
    target.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, target)
    print(f"Created {target.name}, {len(cells)} cells; execution still required")


if __name__ == "__main__":
    build()
