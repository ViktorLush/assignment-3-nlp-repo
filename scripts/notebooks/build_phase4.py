"""Generate the Kaggle orchestrator from the registered configuration contract."""

import ast
import json
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from toxicity.phase4.configuration import contract, digest


def acquisition_helpers(root):
    """Embed these exact standard-library helpers; do not hand-maintain copies."""
    code = "import hashlib, json, os, re, shutil, stat, subprocess, sys, tempfile\nfrom pathlib import Path, PurePosixPath\nfrom zipfile import ZipFile\n"
    for filename, names in (
        ("configuration.py", {"read", "digest"}),
        ("kaggle.py", {"safe_extract", "obtain_repository"}),
    ):
        source = (root / "src/toxicity/phase4" / filename).read_text()
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                code += "\n\n" + ast.get_source_segment(source, node)
    return code


def build(root=ROOT, output=None):
    root = Path(root)
    cfg, _, _ = contract(root)
    manifest_path = cfg["manifest_path"]
    expected = digest(root / manifest_path) if (root / manifest_path).exists() else ""
    defaults = cfg["runtime_defaults"]
    n = nbformat.v4
    cells = [
        n.new_markdown_cell("""# Phase 4 — reproducible Kaggle research

Enable Internet and a Tesla T4 GPU. One GPU is used; two cards do not combine memory. The notebook bootstraps the pinned Python 3.12 interpreter even when its kernel is Python 3.13 or newer. Models, dependencies, folds and scientific settings come from the verified repository registration.

Before Run All, select an **exact pushed Git SHA**, or mount the supplied source ZIP and paste its SHA256 from the adjacent JSON receipt. No model definitions, manifests or package versions need editing. The source must match this notebook's embedded registration fingerprint. The code never pushes, uploads or alters historical submissions.

Default smoke uses two synthetic examples. Actual T4 inference, peak fit, corpus JSON reliability and full Kaggle Run All remain unverified until real output evidence is collected. Only official mounted data may be used for downstream fitting. The official course report template still requires sign-in."""),
        n.new_code_cell(f"""# Edit only source selection and these operational settings.
REPO_URL = "https://github.com/ViktorLush/assignment-3-nlp-repo.git"
GIT_REVISION = ""  # REQUIRED exact pushed 40-character SHA when REPO_ARCHIVE is None.
REPO_ARCHIVE = None  # Alternative: mounted phase4_source.zip.
REPO_ARCHIVE_SHA256 = ""  # Copy from phase4_source.json for the ZIP alternative.
PRIVATE_REPO = False
GITHUB_SECRET_NAME = "GITHUB_TOKEN"
REPO_DIR = "/kaggle/working/assignment-3-nlp-repo"
MODE = "smoke"  # Set "full" after reviewing smoke evidence; same directory/environment resumes.
METHODS = {json.dumps(defaults["methods"])}
TRAIN_PATH = {json.dumps(defaults["train_path"])}
TEST_PATH = {json.dumps(defaults["test_path"])}
RESUME = True
RESUME_FROM = None  # Mounted prior phase4_artifacts.zip or extracted result directory.
OUTPUT_DIR = None  # None selects the registered default; new numerical settings require new output.
CHECKPOINT_CACHE = None  # None selects the default. A verified writable mounted HF cache is allowed.
HF_HUB_OFFLINE = False
"""),
        n.new_markdown_cell(
            "## Acquire and verify the source\n\nThe collapsed helper cell is generated from repository utilities and uses only the standard library. No ML package is imported into the notebook kernel."
        ),
        n.new_code_cell(
            acquisition_helpers(root), metadata={"jupyter": {"source_hidden": True}}
        ),
        n.new_code_cell(f"""EXPECTED_MANIFEST_PATH = {json.dumps(manifest_path)}
EXPECTED_MANIFEST_SHA256 = {json.dumps(expected)}
if not Path("/kaggle/working").is_dir():
    raise RuntimeError("Run this notebook on Kaggle. Local verification uses synthetic/mocked tests.")
# Before every subprocess or CUDA import, including source/bootstrap subprocesses.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
if MODE not in {{"smoke", "full"}}:
    raise ValueError("MODE must be smoke or full")
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], check=True)
repo = Path(REPO_DIR)
with tempfile.TemporaryDirectory() as temporary:
    git_env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    if PRIVATE_REPO and REPO_ARCHIVE is None:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret(GITHUB_SECRET_NAME)
        askpass = Path(temporary) / "askpass.py"
        askpass.write_text("#!/usr/bin/env python3\\nimport os,sys\\nprint('x-access-token' if 'username' in sys.argv[1].lower() else os.environ['PHASE4_GITHUB_TOKEN'])\\n")
        askpass.chmod(0o700)
        git_env.update(GIT_ASKPASS=str(askpass), PHASE4_GITHUB_TOKEN=token)
    resolved = obtain_repository(repo, revision=GIT_REVISION, url=REPO_URL, archive=REPO_ARCHIVE,
                                 archive_sha256=REPO_ARCHIVE_SHA256, git_env=git_env)
    git_env.pop("PHASE4_GITHUB_TOKEN", None)
    if PRIVATE_REPO and REPO_ARCHIVE is None:
        del token
if not EXPECTED_MANIFEST_SHA256 or digest(repo / EXPECTED_MANIFEST_PATH) != EXPECTED_MANIFEST_SHA256:
    raise ValueError("Notebook/source registration differs. Use the reviewed source snapshot and its generated notebook.")
manifest = read(repo / EXPECTED_MANIFEST_PATH)
expected_files = dict(manifest["source_sha256"], **manifest["configuration_sha256"])
expected_files.update({{
    "requirements-phase4.txt": manifest["dependency_file_sha256"],
    "requirements-phase4.lock.txt": manifest["dependency_lock_sha256"],
    manifest["source_review_path"]: manifest["source_review_sha256"],
}})
changed = [p for p, sha in expected_files.items() if not (repo / p).is_file() or digest(repo / p) != sha]
if changed:
    raise ValueError("Source/configuration mismatch: " + ", ".join(changed))
sys.path.insert(0, str(repo / "src"))
from toxicity.phase4.configuration import contract, runtime_config, verify_source
from toxicity.phase4.kaggle import bootstrap_python, environment_location, gpu_environment, resources
verify_source(repo, EXPECTED_MANIFEST_PATH, expected_manifest_sha256=EXPECTED_MANIFEST_SHA256)
contract_config, models, environment = contract(repo)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = environment["cublas_workspace_config"]
print("Verified source:", resolved, "Notebook kernel:", sys.version.split()[0])
"""),
        n.new_markdown_cell(
            "## Bootstrap Python and the complete dependency environment\n\nThe kernel creates only a small pinned uv tool environment. uv installs the exact managed Python and a separate hash-locked scientific environment. Reuse does not reinstall packages. Partial environments are preserved under an incomplete suffix. The required kernels library is pinned; remote kernels and FlashAttention are disabled. Nothing is manually upgraded after installation."
        ),
        n.new_code_cell("""runtime = runtime_config(repo)
registered_runtime = read(repo / contract_config["runtime_path"])
if runtime != registered_runtime:
    raise ValueError("Generated runtime template differs from authoritative configuration")
CHECKPOINT_CACHE = CHECKPOINT_CACHE or runtime["checkpoint_cache"]
work_dir = Path("/kaggle/working/phase4-runtime")
work_dir.mkdir(exist_ok=True)
install_log = Path("/kaggle/working/phase4_install.log")
installed = (environment_location(repo, work_dir)[0] / "phase4_environment.json").is_file()
print(resources("/kaggle/working", environment, CHECKPOINT_CACHE, models, before_install=not installed))
runtime_python = bootstrap_python(repo, work_dir, log_path=install_log)
print("Experiment interpreter:", runtime_python)
print(resources("/kaggle/working", environment, CHECKPOINT_CACHE, models))
"""),
        n.new_markdown_cell(
            "## Validate environment, inputs and registration\n\nAll lock pins and installed dependency requirements are checked together, followed by architecture imports and CUDA. These checks happen before Study initialization and model downloads. Input hashes, fixed799-row group-isolated folds and saved OOF references must match. The historical201 rows are not an independent holdout."
        ),
        n.new_code_cell("""OUTPUT_DIR = OUTPUT_DIR or runtime["output_dir"]
if not RESUME:
    from uuid import uuid4
    OUTPUT_DIR += "-" + uuid4().hex[:12]
    RESUME_FROM = None
out = Path(OUTPUT_DIR)
if RESUME_FROM and not out.exists():
    prior = Path(RESUME_FROM)
    if prior.is_dir():
        if any(p.is_symlink() for p in prior.rglob("*")):
            raise ValueError("Resume directory contains symlinks; mount its result ZIP instead")
        shutil.copytree(prior, out)
    else:
        safe_extract(prior, out)
for path in [TRAIN_PATH, TEST_PATH]:
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing official input: {path}. Attach the authorized Kaggle dataset.")
runtime.update(mode=MODE, methods=METHODS, resume=True, train_path=TRAIN_PATH, test_path=TEST_PATH,
               output_dir=str(out), cache_dir=str(out / "cache"), checkpoint_cache=CHECKPOINT_CACHE,
               source_revision=resolved)
config_path = Path("/kaggle/working/phase4_runtime.json")
config_path.write_text(json.dumps(runtime, indent=2))
env = gpu_environment(environment, repo, offline=HF_HUB_OFFLINE)
env.update(PHASE4_TRAIN_PATH=TRAIN_PATH, PHASE4_TEST_PATH=TEST_PATH)
LOG_DIR = Path("/kaggle/working/phase4_logs")
LOG_DIR.mkdir(exist_ok=True)
with (LOG_DIR / "preflight.log").open("a") as log:
    subprocess.run([runtime_python, "-m", "toxicity.phase4.dependencies", "--root", str(repo),
                    "--output", "/kaggle/working/phase4_preflight.json"], cwd=repo, env=env,
                   stdout=log, stderr=subprocess.STDOUT, check=True)
print("Dependency/architecture/CUDA preflight passed. Evidence: /kaggle/working/phase4_preflight.json")

def run_stage(stage, *, full=False, check=True, extra=()):
    command = [runtime_python, "-m", "toxicity.phase4.runner", "--root", str(repo), "--config", str(config_path), "--stage", stage]
    if full:
        command.append("--full")
    log_path = LOG_DIR / (stage + ".log")
    with log_path.open("a") as log:
        result = subprocess.run(command + list(extra), cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT)
    if check and result.returncode:
        raise RuntimeError(f"Stage {stage} failed. Inspect {log_path} and /kaggle/working/phase4_failures. Expensive stages remain blocked.")
    print(stage + ":", "completed" if result.returncode == 0 else "incomplete; see " + str(log_path))
    return result.returncode

run_stage("prepare")
shutil.copyfile("/kaggle/working/phase4_preflight.json", out / "dependency_preflight.json")
print(read(out / "data_validation.json"))
"""),
        n.new_markdown_cell(
            "## Unit tests and required GPU smoke\n\nTests use synthetic data, tiny random models and saved references. Smoke then generates labels, norms and frames for two fabricated texts and checks the actual encoder. Failure stops Run All and preserves diagnostics. Completed smoke can be reused when switching to full with the same execution identity/hardware."
        ),
        n.new_code_cell("""with (LOG_DIR / "tests.log").open("w") as log:
    tests = subprocess.run([runtime_python, "-m", "pytest", "-q"], cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT)
if tests.returncode:
    raise RuntimeError(f"Tests failed; inspect {LOG_DIR / 'tests.log'}")
print("Unit/integration tests passed")
try:
    run_stage("smoke")
finally:
    run_stage("diagnostics", check=False)
    run_stage("bundle", check=False)
print(read(out / "gpu_smoke.json"))
"""),
    ]
    for method, description in (
        (
            "retrieval",
            "Six kNN settings; zero-shot, random5 and retrieval5. All neighbors are fitting-partition rows only.",
        ),
        (
            "cultural_norms",
            "Norm representations only, original+norms, and retrieval5+norms. No external country rules.",
        ),
        (
            "pragmatics",
            "Pragmatic frames only, original+frames, and retrieval5+frames. No added norms.",
        ),
    ):
        cells += [
            n.new_markdown_cell(
                f"## {method}\n\n{description} Completed folds and valid per-row generations are reused; a method needs all registered folds/configurations before selection."
            ),
            n.new_code_cell(f'''if MODE == "full" and "{method}" in METHODS:
    run_stage("{method}", full=True, check=False)
else:
    print("{method}: full evaluation not executed")
'''),
        ]
    cells += [
        n.new_markdown_cell(
            "## Compare, freeze and export\n\nPreserves the official metric, candidate selection, group-aware uncertainty and submission contract. Incomplete methods cannot export. Existing Phase1–3 submissions remain historical. No competition upload occurs."
        ),
        n.new_code_cell("""if MODE == "full":
    run_stage("finalize", full=True, check=False)
run_stage("report")
print((out / "comparison_report.md").read_text())
"""),
        n.new_markdown_cell(
            "## Download evidence\n\nSave the bundle after every session. It includes raw generation/parsing failures, tokens/truncation, stage markers, source/runtime configuration, folds, metrics and completed submissions. Checkpoint weights and embedding caches are omitted; preserve them separately as a private Kaggle dataset. Use RESUME_FROM on the next session. GPU smoke is necessary but does not establish corpus reliability or throughput."
        ),
        n.new_code_cell("""for source in [Path("/kaggle/working/phase4_install.log"), config_path]:
    if source.exists():
        shutil.copyfile(source, out / source.name)
shutil.copytree(LOG_DIR, out / "stage_logs", dirs_exist_ok=True)
run_stage("bundle")
from IPython.display import FileLink, display
display(FileLink(str(out / "phase4_artifacts.zip")))
for method in METHODS:
    archive = out / f"{method}_submission.zip"
    if archive.exists():
        display(FileLink(str(archive)))
"""),
    ]
    for index, cell in enumerate(cells):
        cell.id = f"phase4-{index:02d}"
    notebook = n.new_notebook(
        cells=cells,
        metadata=dict(
            kernelspec=dict(display_name="Python 3", language="python", name="python3"),
            language_info=dict(name="python", version="3.12"),
        ),
    )
    path = Path(output) if output else root / "notebooks/phase4_research_kaggle.ipynb"
    path.parent.mkdir(exist_ok=True)
    nbformat.write(notebook, path)
    print(path)
    return notebook


if __name__ == "__main__":
    build()
