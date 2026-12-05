"""Embed the Phase 3 implementation, verified records and replay instructions."""

import base64
import io
from zipfile import ZIP_DEFLATED, ZipFile

import nbformat as nbf
from common import ROOT, notebook_cells

OUT = ROOT / "artifacts/phase3"


def bundle():
    paths = list((ROOT / "src/toxicity").glob("*.py")) + list(
        (ROOT / "tests").glob("test_*.py")
    )
    paths += [
        ROOT / "requirements-phase3.lock.txt",
        ROOT / "pytest.ini",
        ROOT / "artifacts/phase1/split.json",
    ]
    for identifier in [
        "lexical-wc-original-C1-a1",
        "semantic-wc-original-C0.3-a1",
        "hybrid-w-original-C0.1-a1",
    ]:
        paths += [
            ROOT / f"artifacts/phase2/{folder}/{identifier}.{suffix}"
            for folder, suffix in [("configurations", "json"), ("predictions", "npz")]
        ]
    for p in OUT.rglob("*"):
        if p.is_file() and not any(
            x in p.relative_to(OUT).parts for x in ("cache", "__pycache__")
        ):
            if p.suffix in (
                ".json",
                ".npz",
                ".md",
                ".csv",
                ".png",
            ) and not p.name.startswith("notebook"):
                paths.append(p)
    archive = ROOT / "artifacts/submission_phase3.zip"
    if archive.exists():
        paths.append(archive)
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as z:
        for p in sorted(set(paths)):
            z.write(p, str(p.relative_to(ROOT)))
    return base64.b64encode(buffer.getvalue()).decode()


def main():
    cells, md, code = notebook_cells()
    md("""# NLP Assignment 3 — Phase 3

This standalone notebook contains the implementation and measured Phase 3 records. It predicts majority-vote annotation targets in the order Ethiopia, India, Italy, Nigeria, Russia. It preserves the previous studies.

**Execution modes:** the default verifies and resumes embedded completed experiments, recomputes tables and diagnostic metrics, and checks the submission. Set `PHASE3_RETRAIN=1` **before the kernel starts** for full retraining from pinned public checkpoints using exactly the registered five folds. That mode performs real training, can take substantially longer, and requires model downloads or an existing weight cache. Cached replay is not fresh retraining; its verification log says which mode ran. MPS has a documented nondeterministic scatter operation. CUDA dispatch is implemented but has not been tested on this project.

The official course notebook template is still inaccessible behind sign-in; this is a provisional executable report. Review the work and disclose assistance as required by course policy.""")
    code("""import importlib.metadata as metadata
import os, subprocess, sys
# All pinned dependencies are embedded below. Install only if versions differ.
RETRAIN = os.environ.get("PHASE3_RETRAIN", "0") == "1"
os.environ["PHASE3_CACHED_REPLAY"] = "0" if RETRAIN else "1"
print("Mode:", "full retraining" if RETRAIN else "verified cached replay")""")
    md("""## Isolated project and dependencies

The embedded bundle contains code, tests, protocol, historical reference predictions and completed experimental records. It contains no training/test CSV or large model weights. A new isolated directory avoids changing the original studies. Set `PHASE3_CHECKPOINT_CACHE` to reuse previously downloaded pinned checkpoints; otherwise the Hugging Face public download runs locally without uploading input text.""")
    code(
        '''import base64, io, json, shutil, tempfile
from pathlib import Path
from zipfile import ZipFile
BUNDLE = "'''
        + bundle()
        + """"
WORK = Path(tempfile.mkdtemp(prefix="assignment3-phase3-notebook-"))
with ZipFile(io.BytesIO(base64.b64decode(BUNDLE))) as archive:
    for member in archive.infolist():
        relative = Path(member.filename)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe bundle path")
        if RETRAIN and member.filename.startswith("artifacts/phase3/"):
            keep = member.filename in ("artifacts/phase3/experiment_manifest.json", "artifacts/phase3/cv_splits.npz", "artifacts/phase3/environment.json", "artifacts/phase3/nested_frozen_protocol.json") or member.filename.startswith(("artifacts/phase3/sources/", "artifacts/phase3/references/"))
            if not keep:
                continue
        if RETRAIN and member.filename == "artifacts/submission_phase3.zip":
            continue
        target = WORK / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(member))
required = []
for line in (WORK / "requirements-phase3.lock.txt").read_text().splitlines():
    if "==" not in line:
        continue
    name, expected = line.split("==", 1)
    try:
        actual = metadata.version(name)
    except metadata.PackageNotFoundError:
        actual = None
    if actual != expected:
        required.append(line)
if required:
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(WORK / "requirements-phase3.lock.txt")], check=True)
print("Isolated working directory:", WORK)"""
    )
    md("""## Authorized dataset acquisition

Download the official training and test CSVs after signing in through [CodaBench Files / Starting Kit](https://www.codabench.org/competitions/18753/). No working authorized direct URL has been verified, so no download URL is fabricated. This remains a course reproducibility limitation. Set `TOXICITY_TRAIN_PATH` and `TOXICITY_TEST_PATH` to those local CSVs. The defaults below use the original project layout. Only official labeled training data are used for downstream training. Test text is never used for selection.""")
    code("""TRAIN_PATH = Path(os.environ.get("TOXICITY_TRAIN_PATH", "data/public_data/train.csv")).resolve()
TEST_PATH = Path(os.environ.get("TOXICITY_TEST_PATH", "data/test.csv")).resolve()
for source, relative in [(TRAIN_PATH, "data/public_data/train.csv"), (TEST_PATH, "data/test.csv")]:
    if not source.is_file():
        raise FileNotFoundError(f"Acquire official data manually and set explicit paths; missing: {source}")
    target = WORK / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
sys.path.insert(0, str(WORK / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(WORK / ".cache/matplotlib"))
from toxicity.data import sha256, load_train, load_test
from toxicity.phase1 import write_json
from toxicity.phase3_core import Study
OUTPUT = WORK / "artifacts/phase3"
# This isolated replay has a smaller, explicit preservation scope than the
# original project's 261-file ledger. No original project files are writable here.
protected = {}
for prefix in ("data", "artifacts/phase1", "artifacts/phase2"):
    for path in (WORK / prefix).rglob("*"):
        if path.is_file():
            protected[str(path.relative_to(WORK))] = sha256(path)
write_json(OUTPUT / "preservation_hashes.json", protected)
frame, labels = load_train(WORK / "data/public_data/train.csv")
test = load_test(WORK / "data/test.csv")
assert labels.shape == (1000, 5) and len(test) == 1000
assert sha256(WORK / "data/test.csv") == "5f659c69a4adf7cced8c3d3d34cffd36e8df4650d72ac70536241c61454b616f"
study = Study(WORK, OUTPUT)
print(study.verify_preservation())
print("Train:", labels.shape, "fit rows:", len(study.ids), "CV folds:", sorted(set(study.folds)))""")
    md("""## Contract and unit tests

Tests cover the official class-macro metric, lossless export including commas/quotes/newlines, group integrity, fold-local features, Qwen pooling, culture expansion, real tiny-DeBERTa BCE/gradients/freezing, epoch-checkpoint resume, and the single global selection/export policy.""")
    code("""result = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=WORK, text=True, capture_output=True)
print(result.stdout)
if result.returncode:
    print(result.stderr)
    result.check_returncode()
subprocess.run([sys.executable, "-m", "pip", "check"], check=True)""")
    md("""## Sequential evaluation

Every stage below executes its registered implementation. Completed experiments resume only after verifying the manifest, aligned row/fold/group IDs, probability validity and prediction hashes. Default replay uses embedded measured results. Full retraining performs model loading and new CV fits. Outer-fold labels are never used for epoch selection. The201-row holdout is historical only. No test inference occurs before global selection is frozen.""")
    for stage in [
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
    ]:
        md("### " + stage)
        code(f'''subprocess.run([sys.executable, "-m", "toxicity.phase3", "--root", str(WORK), "--output", str(OUTPUT), "--stage", "{stage}"],
    cwd=WORK, env={{**os.environ, "PYTHONPATH": str(WORK / "src")}}, check=True)''')
    md("""## Measured results and interpretation

Mean fold F1 and pooled OOF diagnostics are separately labeled. Fold SD and conditional bootstrap intervals do not establish independent significance. Broader implicit-toxicity or cultural-understanding claims require independently annotated error categories.""")
    code("""from toxicity.phase3_report import build_report
build_report(study)
import pandas as pd
from IPython.display import display, Markdown, Image
display(pd.read_csv(OUTPUT / "experiment_results.csv"))
display(Markdown((OUTPUT / "PHASE3_REPORT.md").read_text()))
display(Image(filename=str(OUTPUT / "plots/adaptation_ablation.png")))""")
    md("""## Submission and execution evidence

A candidate ZIP is produced only when the preregistered improvement criterion holds. It is never uploaded automatically. Existing Phase1 and later owner-requested final ZIPs remain unchanged. The student must supply evaluated CodaBench submission evidence after upload. The original owner-reported score is not a new Phase3 result.""")
    code("""from toxicity.export import validate_submission
selection = json.loads((OUTPUT / "model_selection.json").read_text())
if selection["export_criterion_met"]:
    verified = validate_submission(WORK / "artifacts/submission_phase3.zip", test["Input Data"])
    print(verified)
else:
    print("Registered improvement criterion not met; no Phase3 candidate.")
print(study.verify_preservation())
record = {"mode": "full_retraining" if RETRAIN else "verified_cached_replay", "working_directory": str(WORK),
          "selected": selection["selected_config"], "prior_artifacts_unchanged": True,
          "fresh_model_training_in_this_notebook": RETRAIN}
write_json(OUTPUT / "notebook_mode.json", record)
print(record)""")
    notebook = nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
                "language": "python",
            },
            "language_info": {"name": "python"},
        },
    )
    target = ROOT / "artifacts/notebooks/assignment3_phase3.ipynb"
    target.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, target)
    print("Wrote notebook", len(cells), "cells")


if __name__ == "__main__":
    main()
