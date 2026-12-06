"""Small standard-library helpers for isolated Kaggle execution; no ML imports."""

import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath
from uuid import uuid4
from zipfile import ZipFile

from .configuration import contract, digest, identity, read, verify_source


def gpu_environment(environment, root=None, *, offline=False):
    result = dict(os.environ)
    result.pop("PYTHONPATH", None)
    result.update(
        CUBLAS_WORKSPACE_CONFIG=environment["cublas_workspace_config"],
        USE_HUB_KERNELS=environment["use_hub_kernels"],
        CUDA_VISIBLE_DEVICES="0",
        PYTHONHASHSEED="42",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        HF_HUB_OFFLINE="1" if offline else "0",
        MPLBACKEND="Agg",
        PYTHONNOUSERSITE="1",
    )
    if root is not None:
        result["PYTHONPATH"] = str(Path(root) / "src")
    return result


def safe_extract(archive, destination, *, expected_sha256=None):
    """Validate the entire archive before writing; publish an extracted tree atomically."""
    archive, destination = Path(archive), Path(destination)
    if expected_sha256 and digest(archive) != expected_sha256:
        raise ValueError("Archive SHA256 mismatch")
    if destination.exists():
        raise ValueError("Archive destination already exists; no files overwritten")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z:
        entries, seen, size = z.infolist(), set(), 0
        for entry in entries:
            name = entry.filename
            path = PurePosixPath(name)
            if (
                not name
                or not path.parts
                or path.is_absolute()
                or ".." in path.parts
                or "\\" in name
                or ":" in name
                or name.startswith("/")
                or str(path) in seen
                or stat.S_ISLNK(entry.external_attr >> 16)
                or entry.flag_bits & 1
            ):
                raise ValueError(f"Unsafe/duplicate archive member: {name}")
            seen.add(str(path))
            size += entry.file_size
        if size > 512 * 2**20 or len(entries) > 5000:
            raise ValueError("Archive exceeds the source/result extraction budget")
        if size + 2**30 > shutil.disk_usage(destination.parent).free:
            raise ValueError("Insufficient disk to safely extract archive")
        with tempfile.TemporaryDirectory(
            prefix=".phase4-extract-", dir=destination.parent
        ) as temp:
            tree = Path(temp) / "tree"
            tree.mkdir()
            for entry in entries:
                target = tree / entry.filename
                if entry.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(entry) as source, target.open("xb") as output:
                        shutil.copyfileobj(source, output)
            tree.replace(destination)
    return destination


def obtain_repository(
    destination,
    *,
    revision=None,
    url=None,
    archive=None,
    archive_sha256=None,
    git_env=None,
):
    destination = Path(destination)
    if archive:
        if not archive_sha256 or not re.fullmatch(r"[0-9a-f]{64}", archive_sha256):
            raise ValueError("Repository ZIP requires an expected SHA256")
        if destination.exists():
            receipt = read(destination / "SOURCE_ARCHIVE.json")
            if receipt["archive_sha256"] != archive_sha256:
                raise ValueError(
                    "Existing checkout is from another archive; choose a fresh repository directory"
                )
            return receipt["source_revision"]
        safe_extract(archive, destination, expected_sha256=archive_sha256)
        receipt = dict(
            archive_sha256=archive_sha256, source_revision="snapshot:" + archive_sha256
        )
        (destination / "SOURCE_ARCHIVE.json").write_text(
            json.dumps(receipt, indent=2) + "\n"
        )
        return receipt["source_revision"]
    if not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(
            "Set GIT_REVISION to the exact pushed 40-character commit SHA, or mount the verified source ZIP"
        )
    env = dict(os.environ if git_env is None else git_env, GIT_TERMINAL_PROMPT="0")
    existing = destination.exists()
    if not existing:
        subprocess.run(
            [
                "git",
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                url,
                str(destination),
            ],
            check=True,
            env=env,
            capture_output=True,
        )
    if (
        existing
        and subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=destination, text=True, env=env
        ).strip()
    ):
        raise ValueError(
            "Checkout has local changes; preserve it and use a new repository directory"
        )
    subprocess.run(
        ["git", "fetch", "origin", revision],
        cwd=destination,
        check=True,
        env=env,
        capture_output=True,
    )
    actual = subprocess.check_output(
        ["git", "rev-parse", "FETCH_HEAD"], cwd=destination, text=True, env=env
    ).strip()
    if actual != revision:
        raise ValueError("Fetched repository revision differs from the requested SHA")
    subprocess.run(
        ["git", "checkout", "--detach", revision],
        cwd=destination,
        check=True,
        env=env,
        capture_output=True,
    )
    return actual


def interpreter_version(python, *, env=None):
    return subprocess.check_output(
        [str(python), "-c", "import platform; print(platform.python_version())"],
        text=True,
        env=env,
    ).strip()


def environment_location(root, work_dir):
    _, _, environment = contract(root)
    key = identity(
        dict(
            python=environment["python_version"],
            lock=digest(Path(root) / environment["lockfile"]),
            infrastructure=environment,
        )
    )
    return Path(work_dir) / ("env-" + key[:16]), key


def bootstrap_python(root, work_dir, *, log_path, kernel_python=sys.executable):
    """The notebook kernel may be 3.13+. Only uv's isolated tool env uses it."""
    root, work_dir = Path(root), Path(work_dir)
    _, _, environment = contract(root)
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("The experiment environment targets Kaggle Linux x86_64")
    env = gpu_environment(environment)
    env.update(
        UV_PYTHON_INSTALL_DIR=str(work_dir / "python"),
        UV_CACHE_DIR=str(work_dir / "uv-cache"),
    )
    tool = work_dir / ("uv-" + environment["uv_version"])
    uv = tool / "bin/uv"
    target, key = environment_location(root, work_dir)
    python, stamp = target / "bin/python", target / "phase4_environment.json"
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(log_path).open("a") as log:

        def run(command):
            subprocess.run(
                list(map(str, command)),
                check=True,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

        if not uv.is_file():
            run([kernel_python, "-m", "venv", tool])
            run(
                [
                    tool / "bin/python",
                    "-m",
                    "pip",
                    "install",
                    "--no-cache-dir",
                    "--no-deps",
                    "--require-hashes",
                    "-r",
                    root / environment["bootstrap_lockfile"],
                ]
            )
        actual_uv = (
            subprocess.check_output([str(uv), "--version"], text=True, env=env)
            .strip()
            .split()[1]
        )
        if actual_uv != environment["uv_version"]:
            raise ValueError(
                "Bootstrap uv version mismatch; preserve the tool environment and use a fresh work directory"
            )
        if stamp.exists():
            if (
                read(stamp)["identity"] != key
                or interpreter_version(python, env=env) != environment["python_version"]
            ):
                raise ValueError("Isolated interpreter fingerprint/version mismatch")
        else:
            if target.exists():
                # Preserve an interrupted environment instead of mixing partial installs.
                failed = target.with_name(
                    target.name + "-incomplete-" + uuid4().hex[:12]
                )
                target.rename(failed)
            run([uv, "python", "install", environment["python_version"]])
            run(
                [
                    uv,
                    "venv",
                    "--managed-python",
                    "--python",
                    environment["python_version"],
                    target,
                ]
            )
            if interpreter_version(python, env=env) != environment["python_version"]:
                raise ValueError(
                    "Bootstrapped interpreter is not the pinned Python version"
                )
            run(
                [
                    uv,
                    "pip",
                    "install",
                    "--python",
                    python,
                    "--no-cache",
                    "--require-hashes",
                    "-r",
                    root / environment["lockfile"],
                ]
            )
            run([python, "-m", "pip", "check"])
            stamp.write_text(
                json.dumps(
                    dict(
                        identity=key,
                        python=environment["python_version"],
                        lock_sha256=digest(root / environment["lockfile"]),
                    ),
                    indent=2,
                )
                + "\n"
            )
        # Always validate a reused environment; never trust the stamp alone.
        run([python, "-m", "pip", "check"])
    return str(python)


def resources(work_dir, environment, checkpoint_cache, models, *, before_install=False):
    """Conservative disk/RAM checks; estimates do not establish peak inference fit."""
    missing = []
    for model in models.values():
        folder = (
            Path(checkpoint_cache)
            / ("models--" + model["model_id"].replace("/", "--"))
            / "snapshots"
            / model["revision"]
        )
        index = folder / "model.safetensors.index.json"
        weights = (
            set(read(index)["weight_map"].values())
            if index.is_file()
            else {"model.safetensors"}
        )
        if not (folder / "config.json").is_file() or not all(
            (folder / p).is_file() for p in weights
        ):
            missing.append(model["model_id"])
    required = (environment["checkpoint_estimate_gib"] if missing else 0) + 2
    if before_install:
        required = max(required, environment["minimum_free_disk_gib"] if missing else 9)
    disk = shutil.disk_usage(work_dir).free / 2**30
    ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
    record = dict(
        free_disk_gib=disk,
        system_ram_gib=ram,
        minimum_disk_gib=required,
        missing_checkpoint_estimate=missing,
        device="cuda:0; one GPU only",
        limitation="Estimates only. GPU peak fit requires real smoke evidence.",
    )
    if disk < required or ram < environment["minimum_ram_gib"]:
        raise RuntimeError(
            f"Insufficient resources: {record}. Reuse verified mounted checkpoints/environment, free unrelated session files, or use a larger Kaggle session; historical artifacts are never deleted automatically."
        )
    return record


def checked_repository(root, manifest_path, expected_manifest_sha256):
    return verify_source(
        root, manifest_path, expected_manifest_sha256=expected_manifest_sha256
    )
