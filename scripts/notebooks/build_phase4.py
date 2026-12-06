"""Build the Kaggle orchestrator; never execute inference or evaluation."""

from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]


def build():
    n = nbformat.v4
    cells = [
        n.new_markdown_cell("""# Phase 4 — literature-inspired toxicity classification

Run the expensive experiments on Kaggle GPU. The implementation lives in the repository; this notebook only orchestrates it. Default **smoke** mode uses two synthetic examples and never evaluates the official corpus or exports competition predictions. Switch to **full** after reviewing the registered protocol and the GPU smoke output.

Enable Internet and a GPU (one T4/P100 or larger). Only one GPU is used. Alternatively mount pinned Hugging Face caches and a repository checkout for offline replay. Official data must be mounted through authorized acquisition; no public direct download URL is verified. Do not mount external downstream datasets. The course report template remains sign-in restricted; this is a research notebook, not a verified replacement.

First push the reviewed repository changes yourself. Set `GIT_REVISION` to that commit SHA for exact replay. The code never pushes or uploads submissions."""),
        n.new_code_cell("""# Configuration: edit this cell before running.
REPO_URL = "https://github.com/ViktorLush/assignment-3-nlp-repo.git"
GIT_REVISION = "main"  # Prefer the exact commit SHA after your manual push.
PRIVATE_REPO = False
GITHUB_SECRET_NAME = "GITHUB_TOKEN"  # Kaggle Secrets; read only if PRIVATE_REPO=True.
REPO_DIR = "/kaggle/working/assignment-3-nlp-repo"
OFFLINE_REPO = None  # e.g. a mounted checkout; copied into REPO_DIR.
TRAIN_PATH = "/kaggle/input/assignment-3/public_data/train.csv"
TEST_PATH = "/kaggle/input/assignment-3/test.csv"
USE_REPOSITORY_DATA = False  # Enable only if use of the data stored in your repo is permitted.
METHODS = ["retrieval", "cultural_norms", "pragmatics"]
MODE = "smoke"  # "full" explicitly enables all selected experiments and final inference.
RESUME = True
RESUME_FROM = None  # Mounted prior phase4_artifacts.zip or extracted phase4 directory.
OUTPUT_DIR = "/kaggle/working/phase4-qwen35"
MANIFEST_PATH = "configs/phase4_manifest.json"  # Separate preregistration for every generator.
CACHE_DIR = OUTPUT_DIR + "/cache"
CHECKPOINT_CACHE = "/kaggle/working/hf-cache"
# Offline: point CHECKPOINT_CACHE at a writable copy of a pre-mounted HF cache containing
# both exact revisions, then set HF_HUB_OFFLINE below. Never substitute unpinned weights.
HF_HUB_OFFLINE = False
GENERATION_BATCH_SIZE = 1
EMBEDDING_BATCH_SIZE = 8
REPRESENTATION_BATCH_SIZE = 2
NESTED_KNN = True
INSTALL_DEPENDENCIES = True
VENV_DIR = "/kaggle/working/phase4-venv"  # Isolate pinned packages from the Kaggle image.
GENERATOR = {"model_id": "Qwen/Qwen3.5-4B", "revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "license": "apache-2.0", "loader": "qwen3_5_text", "dtype": "float16", "attention": "sdpa", "sdpa_backend": "math", "enable_thinking": False}
ENCODER = {"model_id": "Qwen/Qwen3-Embedding-0.6B", "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", "license": "apache-2.0"}
"""),
        n.new_markdown_cell(
            "## Inspect resources and obtain the exact repository revision"
        ),
        n.new_code_cell("""import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # Before any GPU subprocess/import.

assert MODE in {"smoke", "full"}
if not Path("/kaggle/working").is_dir():
    raise RuntimeError("Run this notebook on Kaggle. Local verification uses mocks and tests.")
print("Python:", sys.version.split()[0], "Free disk GiB:", round(shutil.disk_usage("/kaggle/working").free / 2**30, 1))
print("RAM GiB:", round(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30, 1))
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], check=True)
repo = Path(REPO_DIR)
with tempfile.TemporaryDirectory() as temporary:
    git_env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    if PRIVATE_REPO:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret(GITHUB_SECRET_NAME)
        askpass = Path(temporary) / "askpass.py"
        askpass.write_text("#!/usr/bin/env python3\\nimport os,sys\\nprint('x-access-token' if 'username' in sys.argv[1].lower() else os.environ['PHASE4_GITHUB_TOKEN'])\\n")
        askpass.chmod(0o700)
        git_env.update(GIT_ASKPASS=str(askpass), PHASE4_GITHUB_TOKEN=token)
    if not repo.exists():
        if OFFLINE_REPO:
            shutil.copytree(OFFLINE_REPO, repo)
        else:
            subprocess.run(["git", "clone", "--filter=blob:none", REPO_URL, str(repo)], check=True, env=git_env, capture_output=True)
    if not OFFLINE_REPO:
        subprocess.run(["git", "fetch", "origin", GIT_REVISION], cwd=repo, check=True, env=git_env, capture_output=True)
        resolved = subprocess.check_output(["git", "rev-parse", "FETCH_HEAD"], cwd=repo, env=git_env, text=True).strip()
    else:
        resolved = subprocess.check_output(["git", "rev-parse", GIT_REVISION], cwd=repo, text=True).strip()
    subprocess.run(["git", "checkout", "--detach", resolved], cwd=repo, check=True, env=git_env, capture_output=True)
    git_env.pop("PHASE4_GITHUB_TOKEN", None)
    if PRIVATE_REPO:
        del token
print("Repository revision:", resolved)
required = ["configs/phase4_manifest.json", "configs/phase4_kaggle.json", "src/toxicity/phase4/runner.py", "requirements-phase4.lock.txt"]
for name in required:
    if not (repo / name).is_file():
        raise FileNotFoundError(f"{name} missing. Push the Phase 4 changes and select their revision.")
"""),
        n.new_markdown_cell(
            "## Install pinned dependencies\n\nTarget: Linux CPython 3.11/3.12. Runs use fresh subprocesses, so an imported Kaggle package cannot conceal the newly installed version. CUDA installation and real GPU execution are pending until you run this notebook."
        ),
        n.new_code_cell("""if not (3, 11) <= sys.version_info[:2] <= (3, 12):
    raise RuntimeError("This pinned Kaggle environment targets Python3.11/3.12; choose a compatible image before running.")
if not RESUME:
    # A fresh study still reuses its own completed rows/folds across notebook stages.
    import datetime
    OUTPUT_DIR += "-" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    CACHE_DIR = OUTPUT_DIR + "/cache"
    RESUME_FROM = None
out = Path(OUTPUT_DIR)
if RESUME_FROM and not out.exists():
    import zipfile
    prior = Path(RESUME_FROM)
    if prior.is_dir():
        shutil.copytree(prior, out)
    else:
        out.mkdir(parents=True)
        with zipfile.ZipFile(prior) as z:
            for entry in z.infolist():
                target = (out / entry.filename).resolve()
                if not target.is_relative_to(out.resolve()) or entry.is_dir():
                    raise ValueError("Unexpected archive member")
            z.extractall(out)
# A writable mounted cache can be used directly; for read-only HF caches copy them first.
install_log = Path("/kaggle/working/phase4_install.log")
if VENV_DIR:
    runtime_python = str(Path(VENV_DIR) / "bin/python")
    if not Path(runtime_python).is_file():
        if not INSTALL_DEPENDENCIES:
            raise FileNotFoundError("Pinned environment missing. Enable installation or set VENV_DIR=None for an already compatible interpreter.")
        subprocess.run([sys.executable, "-m", "venv", VENV_DIR], check=True)
else:
    runtime_python = sys.executable
if INSTALL_DEPENDENCIES:
    with install_log.open("w") as log:
        result = subprocess.run([runtime_python, "-m", "pip", "install", "--require-hashes", "-r", str(repo / "requirements-phase4.lock.txt")], stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Dependency installation failed; inspect {install_log}")
    print("Pinned dependency installation completed; details:", install_log)
subprocess.run([runtime_python, "-m", "pip", "check"], check=True)
"""),
        n.new_markdown_cell(
            "## Configure data, caches and execution\n\nFull runs reuse the original799-row grouped CV. The201 historical rows do not supply a new independent estimate. All1000 official training rows are used for final refit only after selection. Mounted paths are examples: set them to your actual authorized files. Test labels must remain blank."
        ),
        n.new_code_cell("""runtime = json.loads((repo / "configs/phase4_kaggle.json").read_text())
if USE_REPOSITORY_DATA:
    TRAIN_PATH, TEST_PATH = str(repo / "data/public_data/train.csv"), str(repo / "data/test.csv")
for path in [TRAIN_PATH, TEST_PATH]:
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing official input: {path}. Mount authorized competition files or enable permitted repository data.")
runtime.update(mode=MODE, methods=METHODS, resume=True, train_path=TRAIN_PATH, test_path=TEST_PATH,
               output_dir=OUTPUT_DIR, cache_dir=CACHE_DIR, checkpoint_cache=CHECKPOINT_CACHE,
               generator=GENERATOR, encoder=ENCODER, manifest_path=MANIFEST_PATH, generation_batch_size=GENERATION_BATCH_SIZE,
               embedding_batch_size=EMBEDDING_BATCH_SIZE, representation_batch_size=REPRESENTATION_BATCH_SIZE,
               nested_knn=NESTED_KNN, git_revision=resolved)
config_path = Path("/kaggle/working/phase4_runtime.json")
config_path.write_text(json.dumps(runtime, indent=2))
env = dict(os.environ, PYTHONPATH=str(repo / "src"), TOKENIZERS_PARALLELISM="false",
           CUBLAS_WORKSPACE_CONFIG=":4096:8",
           HF_HUB_DISABLE_PROGRESS_BARS="1", MPLBACKEND="Agg", HF_HUB_OFFLINE="1" if HF_HUB_OFFLINE else "0",
           PHASE4_TRAIN_PATH=TRAIN_PATH, PHASE4_TEST_PATH=TEST_PATH)

def run_stage(stage, *, full=False, check=True, extra=()):
    command = [runtime_python, "-m", "toxicity.phase4.runner", "--root", str(repo), "--config", str(config_path), "--stage", stage]
    if full:
        command.append("--full")
    result = subprocess.run(command + list(extra), cwd=repo, env=env)
    if check and result.returncode:
        raise RuntimeError(f"Stage {stage} incomplete. Inspect {OUTPUT_DIR}/{stage}/execution.log; completed folds and generations remain reusable.")
    return result.returncode

run_stage("prepare")
print(json.loads((out / "data_validation.json").read_text()))
print("Mode:", MODE, "Enabled methods:", METHODS)
"""),
        n.new_markdown_cell(
            "## Tests and small GPU smoke\n\nNo full method is enabled until two synthetic examples pass labels/norms/frames parsing and encoder shape checks. A failed smoke stops execution. Structured-output reliability across the corpus remains unmeasured."
        ),
        n.new_code_cell("""with Path("/kaggle/working/phase4_tests.log").open("w") as log:
    tests = subprocess.run([runtime_python, "-m", "pytest", "-q"], cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT)
if tests.returncode:
    raise RuntimeError("Tests failed; inspect /kaggle/working/phase4_tests.log")
print("CPU tests passed; see /kaggle/working/phase4_tests.log")
try:
    run_stage("smoke")
finally:
    run_stage("diagnostics", check=False)
    run_stage("bundle", check=False)
print(json.loads((out / "gpu_smoke.json").read_text()))
"""),
    ]
    for method, description in (
        (
            "retrieval",
            "R1-A/B: k=3/5/10; R1-C zero-shot; R1-D random5; R1-E retrieval5. Optional nested evaluation selects only among the six kNN choices.",
        ),
        (
            "cultural_norms",
            "R2-A norms-only LR, R2-B original+norms LR, R2-C retrieval5+norms. No external norms or country rules.",
        ),
        (
            "pragmatics",
            "R3-A frames-only LR, R3-B original+frames LR, R3-C retrieval5+frames. Norms are not added to this method.",
        ),
    ):
        cells += [
            n.new_markdown_cell(
                f"## {method}\n\n{description}\n\nThis cell can run independently after setup/smoke. Resume reuses valid completed folds and individual JSON generations. For a single fold/configuration, pass `extra=('--folds','0')` or `extra=('--configs','R1-E')`; selection waits for the full registered method."
            ),
            n.new_code_cell(f'''if MODE == "full" and "{method}" in METHODS:
    code = run_stage("{method}", full=True, check=False)
    print("{method}:", "completed" if code == 0 else "incomplete; inspect saved errors")
else:
    print("{method}: full evaluation not executed")
'''),
        ]
    cells += [
        n.new_markdown_cell(
            "## Compare, freeze, refit and export\n\nOne global maximum-mean rule; exact ties favor the existing baseline then registration order. Each fully completed method produces its own experimental candidate, including underperforming candidates. No incomplete export and no automatic upload. The current best Phase3 ZIP is preserved."
        ),
        n.new_code_cell("""if MODE == "full":
    run_stage("finalize", full=True, check=False)
run_stage("report")
print((out / "comparison_report.md").read_text())
"""),
        n.new_markdown_cell(
            "## Download research evidence\n\nDownload the entire bundle after every session, then mount it on the next session and set `RESUME_FROM`. It includes per-row generation caches, fold results, prompts, metrics, errors and valid submissions. Large model weights/embedding caches are omitted; preserve them separately as a private Kaggle dataset for faster offline resume. To reproduce exact existing runs, keep commit, runtime settings, package versions and GPU type fixed. Never publish course data or generated sensitive text without permission."
        ),
        n.new_code_cell("""for name in ["phase4_install.log", "phase4_tests.log"]:
    source = Path("/kaggle/working") / name
    if source.exists():
        shutil.copyfile(source, out / name)
shutil.copyfile(config_path, out / "runtime_config.json")
run_stage("bundle")
from IPython.display import FileLink, display
display(FileLink(str(out / "phase4_artifacts.zip")))
for method in METHODS:
    archive = out / f"{method}_submission.zip"
    if archive.exists():
        display(FileLink(str(archive)))
    else:
        print(method + ": no completed valid submission")
"""),
    ]
    notebook = n.new_notebook(
        cells=cells,
        metadata=dict(
            kernelspec=dict(display_name="Python 3", language="python", name="python3"),
            language_info=dict(name="python", version="3.11"),
        ),
    )
    path = ROOT / "notebooks/phase4_research_kaggle.ipynb"
    path.parent.mkdir(exist_ok=True)
    nbformat.write(notebook, path)
    print(path)


if __name__ == "__main__":
    build()
