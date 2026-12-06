"""Reliability regressions: synthetic files/mocked infrastructure, never corpus models."""

import json
import os
import runpy
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile, ZipInfo

import nbformat
import pytest

from toxicity.phase4 import configuration, dependencies, kaggle, lifecycle
from toxicity.phase4.configuration import (
    contract,
    digest,
    runtime_config,
    runtime_identities,
    source_fingerprints,
    validate_runtime,
    verify_source,
)
from toxicity.phase4.protocol import registered_manifest
from toxicity.phase4.study import Study

ROOT = Path(__file__).resolve().parents[1]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_authoritative_contract_and_registered_snapshots_agree():
    cfg, models, environment = contract(ROOT)
    runtime = runtime_config(ROOT)
    assert runtime == configuration.read(ROOT / cfg["runtime_path"])
    manifest = registered_manifest(ROOT)
    assert models == manifest["models"]
    assert environment == manifest["environment"]
    assert (
        runtime["generator"]["revision"] == "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    )
    assert (
        runtime["train_path"]
        == "/kaggle/input/datasets/viktor7/data-assignment3/data/public_data/train.csv"
    )
    assert (
        runtime["test_path"]
        == "/kaggle/input/datasets/viktor7/data-assignment3/data/test.csv"
    )
    assert environment["python_version"].startswith("3.12.")


def test_aggregate_dependency_validation_and_optional_backend_policy(
    tmp_path, monkeypatch
):
    (tmp_path / "direct.txt").write_text("alpha==1.0\nbeta==2.0\n")
    (tmp_path / "lock.txt").write_text(
        "alpha==1.0 \\\n    --hash=sha256:unused\nbeta==2.0\nmissing==3.0\n"
    )
    env = dict(
        lockfile="lock.txt",
        requirements="direct.txt",
        forbidden_optional_packages=["kernels"],
    )
    installed = dict(alpha="0.9", beta="2.0+cpu", kernels="0.1")

    def version(name):
        if name not in installed:
            raise dependencies.metadata.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(dependencies.metadata, "version", version)
    monkeypatch.setattr(
        dependencies.metadata,
        "requires",
        lambda name: ["beta>=4"] if name == "alpha" else [],
    )
    report = dependencies.dependency_report(tmp_path, env)
    assert report["pins_checked"] == 3
    assert any("alpha: expected 1.0" in e for e in report["errors"])
    assert any("missing: missing" in e for e in report["errors"])
    assert any("kernels==0.1" in e for e in report["errors"])
    assert any("alpha requires beta>=4" in e for e in report["errors"])
    assert not any(e.startswith("beta: expected") for e in report["errors"])


@pytest.fixture
def fake_bootstrap(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(kaggle.platform, "system", lambda: "Linux")
    monkeypatch.setattr(kaggle.platform, "machine", lambda: "x86_64")
    env = contract(ROOT)[2]

    def run(command, **kwargs):
        command = list(map(str, command))
        calls.append((command, kwargs))
        if command[1:3] == ["-m", "venv"]:
            tool = Path(command[3])
            (tool / "bin").mkdir(parents=True)
            (tool / "bin/python").touch()
        if "--no-deps" in command:
            (Path(command[0]).parent / "uv").touch()
        if len(command) > 1 and command[1] == "venv":
            target = Path(command[-1])
            (target / "bin").mkdir(parents=True)
            (target / "bin/python").touch()
        return SimpleNamespace(returncode=0)

    def check_output(command, **kwargs):
        if "--version" in command:
            return "uv " + env["uv_version"] + "\n"
        return env["python_version"] + "\n"

    monkeypatch.setattr(kaggle.subprocess, "run", run)
    monkeypatch.setattr(kaggle.subprocess, "check_output", check_output)
    return calls, env


def test_python313_kernel_bootstraps_pinned312_and_reuses_it(tmp_path, fake_bootstrap):
    calls, env = fake_bootstrap
    args = dict(log_path=tmp_path / "install.log", kernel_python="/kernel/python3.13")
    python = kaggle.bootstrap_python(ROOT, tmp_path / "runtime", **args)
    assert calls[0][0][:3] == ["/kernel/python3.13", "-m", "venv"]
    install = next(c for c, _ in calls if c[1:3] == ["python", "install"])
    assert install[-1] == env["python_version"]
    venv = next(c for c, _ in calls if len(c) > 1 and c[1] == "venv")
    assert "--managed-python" in venv and env["python_version"] in venv
    assert all(kw["env"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8" for _, kw in calls)
    assert any(c[:4] == [python, "-m", "pip", "check"] for c, _ in calls)
    previous = len(calls)
    assert kaggle.bootstrap_python(ROOT, tmp_path / "runtime", **args) == python
    assert len(calls) == previous + 1 and calls[-1][0][1:] == ["-m", "pip", "check"]


def test_interrupted_environment_is_preserved_and_recovered(
    tmp_path, fake_bootstrap, monkeypatch
):
    calls, _ = fake_bootstrap
    actual_run = kaggle.subprocess.run

    def fail_install(command, **kwargs):
        if list(map(str, command))[1:3] == ["pip", "install"]:
            raise subprocess.CalledProcessError(1, command)
        return actual_run(command, **kwargs)

    monkeypatch.setattr(kaggle.subprocess, "run", fail_install)
    args = dict(log_path=tmp_path / "install.log", kernel_python="/kernel/python3.13")
    with pytest.raises(subprocess.CalledProcessError):
        kaggle.bootstrap_python(ROOT, tmp_path / "runtime", **args)
    monkeypatch.setattr(kaggle.subprocess, "run", actual_run)
    python = kaggle.bootstrap_python(ROOT, tmp_path / "runtime", **args)
    assert Path(python).is_file() and list(
        (tmp_path / "runtime").glob("env-*-incomplete-*")
    )


@pytest.mark.parametrize(
    "name", ["../escape", "/absolute", "a/../../escape", "a\\escape", "C:/escape"]
)
def test_archive_paths_rejected_before_publication(tmp_path, name):
    archive = tmp_path / "source.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("valid.txt", "preserve")
        z.writestr(name, "unsafe")
    with pytest.raises(ValueError, match="Unsafe"):
        kaggle.safe_extract(archive, tmp_path / "result")
    assert not (tmp_path / "result").exists()


def test_archive_symlinks_duplicates_hash_and_existing_destination(tmp_path):
    archive = tmp_path / "source.zip"
    with ZipFile(archive, "w") as z:
        info = ZipInfo("link")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        z.writestr(info, "/tmp/outside")
    with pytest.raises(ValueError, match="Unsafe"):
        kaggle.safe_extract(archive, tmp_path / "result")
    with ZipFile(archive, "w") as z:
        z.writestr("a.txt", "first")
        with pytest.warns(UserWarning):
            z.writestr("a.txt", "second")
    with pytest.raises(ValueError, match="duplicate"):
        kaggle.safe_extract(archive, tmp_path / "result")
    with ZipFile(archive, "w") as z:
        z.writestr("sub/a.txt", "complete")
    with pytest.raises(ValueError, match="SHA256"):
        kaggle.safe_extract(archive, tmp_path / "result", expected_sha256="0" * 64)
    kaggle.safe_extract(archive, tmp_path / "result", expected_sha256=digest(archive))
    with pytest.raises(ValueError, match="already exists"):
        kaggle.safe_extract(archive, tmp_path / "result")
    assert (tmp_path / "result/sub/a.txt").read_text() == "complete"


def test_verified_source_zip_reuse_and_git_pin_required(tmp_path):
    archive = tmp_path / "source.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("src/a.py", "# synthetic")
    output = tmp_path / "repo"
    sha = digest(archive)
    revision = kaggle.obtain_repository(output, archive=archive, archive_sha256=sha)
    assert revision == "snapshot:" + sha
    assert (
        kaggle.obtain_repository(output, archive=archive, archive_sha256=sha)
        == revision
    )
    with pytest.raises(ValueError, match="another archive"):
        kaggle.obtain_repository(output, archive=archive, archive_sha256="0" * 64)
    with pytest.raises(ValueError, match="40-character"):
        kaggle.obtain_repository(tmp_path / "git", revision="main", url="unused")


def test_fresh_git_clone_uses_exact_sha_without_false_dirty_failure(
    tmp_path, monkeypatch
):
    calls = []
    sha = "a" * 40
    monkeypatch.setattr(
        kaggle.subprocess, "run", lambda command, **kw: calls.append(command)
    )
    monkeypatch.setattr(
        kaggle.subprocess, "check_output", lambda command, **kw: sha + "\n"
    )
    assert (
        kaggle.obtain_repository(
            tmp_path / "repo", revision=sha, url="https://example.invalid/repo.git"
        )
        == sha
    )
    assert calls[-1] == ["git", "checkout", "--detach", sha]


@pytest.fixture
def initialization(tmp_path):
    split = tmp_path / "folds.npz"
    split.write_bytes(b"unchanged synthetic split")
    manifest = dict(split_sha256=digest(split), scientific="same")
    context = dict(
        run_key="same-key", execution=dict(batch=1), operational=dict(mode="smoke")
    )
    return tmp_path / "study", split, manifest, context


def test_initialization_quarantines_unregistered_files_without_deletion(initialization):
    out, split, manifest, context = initialization
    out.mkdir()
    (out / "failed.log").write_text("original failure")
    lifecycle.initialize_output(out, manifest, context, split, resume=True)
    preserved = list(out.parent.glob("study-unregistered-*"))
    assert (
        len(preserved) == 1
        and (preserved[0] / "failed.log").read_text() == "original failure"
    )
    assert configuration.read(out / "experiment_manifest.json") == manifest


def test_interrupted_initialization_and_missing_context_recover(
    initialization, monkeypatch
):
    out, split, manifest, context = initialization
    original = lifecycle.atomic_json
    writes = []

    def interrupt(path, data):
        writes.append(path)
        if len(writes) == 2:
            raise OSError("simulated interruption")
        original(path, data)

    monkeypatch.setattr(lifecycle, "atomic_json", interrupt)
    with pytest.raises(OSError, match="interruption"):
        lifecycle.initialize_output(out, manifest, context, split, resume=True)
    assert not out.exists() and list(out.parent.glob(".study-initializing-*"))
    monkeypatch.setattr(lifecycle, "atomic_json", original)
    lifecycle.initialize_output(out, manifest, context, split, resume=True)
    (out / "run_context.json").unlink()
    lifecycle.initialize_output(out, manifest, context, split, resume=True)
    assert (out / "initialization_recovery.json").exists()
    assert digest(out / "cv_splits.npz") == digest(split)


def test_resume_mode_paths_methods_allow_compatible_changes(initialization):
    out, split, manifest, context = initialization
    lifecycle.initialize_output(out, manifest, context, split, resume=True)
    changed = dict(
        context,
        operational=dict(
            mode="full", methods=["retrieval"], train_path="moved/train.csv"
        ),
    )
    lifecycle.initialize_output(out, manifest, changed, split, resume=True)
    assert configuration.read(out / "run_context.json")["operational_history"]
    with pytest.raises(ValueError, match="Execution settings"):
        lifecycle.initialize_output(
            out, manifest, dict(context, run_key="different-batch"), split, resume=True
        )
    with pytest.raises(ValueError, match="scientific registration"):
        lifecycle.initialize_output(
            out, dict(manifest, scientific="changed"), context, split, resume=True
        )
    with pytest.raises(ValueError, match="resume is disabled"):
        lifecycle.initialize_output(out, manifest, context, split, resume=False)


def test_actual_scientific_and_execution_contract_reject_drift():
    runtime = runtime_config(ROOT)
    manifest = registered_manifest(ROOT)
    validate_runtime(runtime, manifest)
    execution, _ = runtime_identities(runtime)
    changed = dict(
        runtime,
        mode="full",
        methods=["retrieval"],
        train_path="moved",
        source_revision="new-git-location",
    )
    assert runtime_identities(changed)[0] == execution
    assert runtime_identities(dict(runtime, generation_batch_size=2))[0] != execution
    changed = dict(
        runtime,
        generator=dict(runtime["generator"], revision="0" * 40),
        max_new_tokens=513,
    )
    with pytest.raises(ValueError, match="generator.*generation setting"):
        validate_runtime(changed, manifest)


def test_custom_manifest_and_actual_smoke_to_full_resume(tmp_path):
    # Real data contracts/saved references only; no fitting or checkpoint access.
    manifest = registered_manifest(ROOT)
    alternate = tmp_path / "custom_manifest.json"
    save(alternate, manifest)
    cfg = runtime_config(ROOT)
    cfg.update(
        manifest_path=str(alternate),
        output_dir=str(tmp_path / "study"),
        cache_dir=str(tmp_path / "study/cache"),
        train_path=os.environ.get(
            "PHASE4_TRAIN_PATH", str(ROOT / "data/public_data/train.csv")
        ),
        test_path=os.environ.get("PHASE4_TEST_PATH", str(ROOT / "data/test.csv")),
    )
    smoke = Study(ROOT, cfg)
    full = Study(
        ROOT,
        dict(
            cfg,
            mode="full",
            methods=["retrieval"],
            source_revision="relocated verified source",
        ),
    )
    assert smoke.run_key == full.run_key and full.generator.model is None
    assert len(full.ids) == 799 and len(full.references) == 9
    assert digest(full.output / "cv_splits.npz") == manifest["split_sha256"]
    with pytest.raises(ValueError, match="Execution settings"):
        Study(ROOT, dict(cfg, generation_batch_size=2))


@pytest.mark.parametrize(
    "target",
    ["src/toxicity/example.py", "models.json", "artifacts/phase3/cv_splits.npz"],
)
def test_source_config_and_fold_hash_guards(tmp_path, target):
    paths = [
        "src/toxicity/example.py",
        "models.json",
        "requirements-phase4.txt",
        "requirements-phase4.lock.txt",
        "review.json",
        "artifacts/phase3/cv_splits.npz",
        "artifacts/phase1/split.json",
    ]
    paths += [
        "scripts/notebooks/build_phase4.py",
        "scripts/research/register_phase4.py",
        "scripts/research/verify_phase4.py",
        "scripts/research/package_phase4.py",
    ]
    for p in paths:
        path = tmp_path / p
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# synthetic")
    manifest = dict(
        source_sha256=source_fingerprints(tmp_path),
        configuration_sha256={"models.json": digest(tmp_path / "models.json")},
        dependency_file_sha256=digest(tmp_path / "requirements-phase4.txt"),
        dependency_lock_sha256=digest(tmp_path / "requirements-phase4.lock.txt"),
        source_review_path="review.json",
        source_review_sha256=digest(tmp_path / "review.json"),
        split_sha256=digest(tmp_path / "artifacts/phase3/cv_splits.npz"),
        group_sha256=digest(tmp_path / "artifacts/phase1/split.json"),
        reference_sha256={},
    )
    save(tmp_path / "manifest.json", manifest)
    sha = digest(tmp_path / "manifest.json")
    verify_source(tmp_path, "manifest.json", expected_manifest_sha256=sha)
    (tmp_path / target).write_text("changed")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        verify_source(tmp_path, "manifest.json", expected_manifest_sha256=sha)


def test_preflight_failure_creates_no_study_directory(tmp_path, monkeypatch):
    from toxicity.phase4 import runner

    cfg = runtime_config(ROOT)
    cfg["output_dir"] = str(tmp_path / "study")
    path = tmp_path / "runtime.json"
    save(path, cfg)

    def fail(*a, **kw):
        raise ValueError("all dependency mismatches")

    monkeypatch.setattr(runner, "preflight", fail)
    with pytest.raises(ValueError, match="all dependency"):
        runner.main(["--config", str(path), "--stage", "prepare"])
    assert not Path(cfg["output_dir"]).exists()
    failures = list((tmp_path / "phase4_failures").glob("prepare-*.json"))
    assert (
        len(failures) == 1 and "failed_before_registration" in failures[0].read_text()
    )


def test_notebook_generation_is_current_and_does_not_duplicate_models(tmp_path):
    builder = runpy.run_path(str(ROOT / "scripts/notebooks/build_phase4.py"))
    notebook = builder["build"](output=tmp_path / "notebook.ipynb")
    checked_in = nbformat.read(
        ROOT / "notebooks/phase4_research_kaggle.ipynb", as_version=4
    )
    assert [c.source for c in notebook.cells] == [c.source for c in checked_in.cells]
    code = "\n".join(c.source for c in notebook.cells if c.cell_type == "code")
    assert "GENERATOR = {" not in code and "ENCODER = {" not in code
    assert 'GIT_REVISION = "main"' not in code
    assert "bootstrap_python(repo" in code and 'runtime_python, "-m", "pytest"' in code


def test_existing_registration_cannot_be_overwritten():
    register = runpy.run_path(str(ROOT / "scripts/research/register_phase4.py"))[
        "register"
    ]
    with pytest.raises(ValueError, match="snapshots already exist"):
        register(ROOT)


def test_partial_registration_recovers_runtime_without_replacing_manifest(tmp_path):
    register = runpy.run_path(str(ROOT / "scripts/research/register_phase4.py"))[
        "register"
    ]
    manifest = registered_manifest(ROOT)
    path = tmp_path / "manifest.json"
    save(path, manifest)
    original = path.read_bytes()
    runtime = tmp_path / "runtime.json"
    register(
        ROOT,
        manifest_path=str(path),
        runtime_path=str(runtime),
        output_path=str(tmp_path / "registration"),
    )
    assert path.read_bytes() == original
    assert configuration.read(runtime)["manifest_path"] == str(path)
    assert (
        configuration.read(tmp_path / "registration/experiment_manifest.json")
        == manifest
    )


def test_required_kernels_library_is_pinned_but_remote_execution_disabled(monkeypatch):
    from packaging.requirements import Requirement

    required = [
        Requirement(r)
        for r in dependencies.metadata.requires("transformers")
        if Requirement(r).name == "kernels" and Requirement(r).marker is None
    ]
    environment = contract(ROOT)[2]
    assert required and "kernels" not in environment["forbidden_optional_packages"]
    version = dependencies.locked_versions(ROOT / environment["lockfile"])["kernels"]
    assert all(r.specifier.contains(version) for r in required)
    monkeypatch.setenv("USE_HUB_KERNELS", "YES")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "wrong")
    env = kaggle.gpu_environment(environment, ROOT)
    assert env["USE_HUB_KERNELS"] == "0" and env["CUDA_VISIBLE_DEVICES"] == "0"
    assert env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"


def test_partial_checkpoint_cache_does_not_hide_disk_requirement(tmp_path, monkeypatch):
    _, models, environment = contract(ROOT)
    model = models["generator"]
    folder = (
        tmp_path
        / ("models--" + model["model_id"].replace("/", "--"))
        / "snapshots"
        / model["revision"]
    )
    save(folder / "config.json", {})
    save(
        folder / "model.safetensors.index.json",
        dict(weight_map=dict(a="part1.safetensors", b="part2.safetensors")),
    )
    (folder / "part1.safetensors").touch()
    monkeypatch.setattr(
        kaggle.shutil, "disk_usage", lambda p: SimpleNamespace(free=100 * 2**30)
    )
    monkeypatch.setattr(
        kaggle.os, "sysconf", lambda name: 32 * 2**30 if name == "SC_PHYS_PAGES" else 1
    )
    record = kaggle.resources(tmp_path, environment, tmp_path, models)
    assert model["model_id"] in record["missing_checkpoint_estimate"]
    monkeypatch.setattr(
        kaggle.shutil, "disk_usage", lambda p: SimpleNamespace(free=2**30)
    )
    with pytest.raises(RuntimeError, match="Insufficient resources"):
        kaggle.resources(tmp_path, environment, tmp_path, models)


def test_stage_markers_and_failed_smoke_block_full_work(tmp_path, monkeypatch):
    from toxicity.phase4 import runner

    cfg = runtime_config(ROOT)
    cfg.update(
        output_dir=str(tmp_path / "study"),
        cache_dir=str(tmp_path / "study/cache"),
        train_path=os.environ.get(
            "PHASE4_TRAIN_PATH", str(ROOT / "data/public_data/train.csv")
        ),
        test_path=os.environ.get("PHASE4_TEST_PATH", str(ROOT / "data/test.csv")),
    )
    path = tmp_path / "runtime.json"
    save(path, cfg)
    monkeypatch.setattr(runner, "preflight", lambda *a, **k: None)
    assert runner.main(["--config", str(path), "--stage", "prepare"]) == 0
    marker = configuration.read(tmp_path / "study/stages/prepare.json")
    assert marker["status"] == "completed"

    def failed_smoke(study):
        raise ValueError("synthetic malformed JSON failure")

    monkeypatch.setattr(runner, "gpu_smoke", failed_smoke)
    with pytest.raises(ValueError, match="malformed JSON"):
        runner.main(["--config", str(path), "--stage", "smoke"])
    assert (
        configuration.read(tmp_path / "study/stages/smoke.json")["status"] == "failed"
    )
    assert (tmp_path / "study/gpu_smoke_failure.json").exists()
    assert (tmp_path / "study/phase4_artifacts.zip").exists()
    monkeypatch.setattr(runner, "require_kaggle", lambda: None)
    monkeypatch.setattr(
        Study,
        "evaluate",
        lambda *a, **k: pytest.fail("must not fit before GPU smoke succeeds"),
    )
    save(path, dict(cfg, mode="full"))
    with pytest.raises(FileNotFoundError):
        runner.main(["--config", str(path), "--stage", "retrieval", "--full"])


@pytest.mark.parametrize("field", ["train_path", "test_path"])
def test_changed_input_fails_before_output_initialization(tmp_path, field):
    cfg = runtime_config(ROOT)
    cfg.update(
        output_dir=str(tmp_path / "study"),
        train_path=os.environ.get(
            "PHASE4_TRAIN_PATH", str(ROOT / "data/public_data/train.csv")
        ),
        test_path=os.environ.get("PHASE4_TEST_PATH", str(ROOT / "data/test.csv")),
    )
    changed = tmp_path / "changed.csv"
    changed.write_text("Input Data,Labels\nsynthetic,\n")
    cfg[field] = str(changed)
    with pytest.raises(ValueError, match="fingerprint"):
        Study(ROOT, cfg)
    assert not (tmp_path / "study").exists()
