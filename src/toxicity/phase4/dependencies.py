"""Aggregate lock, installed metadata, architecture and CUDA preflight checks."""

import json
import os
import platform
import re
import sys
from importlib import metadata
from pathlib import Path

from .configuration import contract


def locked_versions(path):
    versions = {}
    for line in Path(path).read_text().splitlines():
        match = re.match(r"^([A-Za-z0-9_.-]+)==([^\s;\\]+)", line)
        if match:
            name, version = match.groups()
            versions[re.sub(r"[-_.]+", "-", name).lower()] = version
    if not versions:
        raise ValueError(f"No exact package pins found: {path}")
    return versions


def dependency_report(root, environment=None):
    """Report every mismatch in one pass, including installed dependency metadata."""
    from packaging.requirements import Requirement
    from packaging.version import Version

    if environment is None:
        _, _, environment = contract(root)
    pins = locked_versions(Path(root) / environment["lockfile"])
    direct = locked_versions(Path(root) / environment["requirements"])
    errors, installed = [], {}
    for name, expected in pins.items():
        try:
            found = metadata.version(name)
            installed[name] = found
            if Version(found).public != expected:
                errors.append(f"{name}: expected {expected}, installed {found}")
        except metadata.PackageNotFoundError:
            errors.append(f"{name}: missing (expected {expected})")
    for name, expected in direct.items():
        if pins.get(name) != expected:
            errors.append(f"Direct specification/lock conflict: {name}=={expected}")
    for name in environment["forbidden_optional_packages"]:
        try:
            found = metadata.version(name)
            errors.append(
                f"Optional backend forbidden in this isolated environment: {name}=={found}"
            )
        except metadata.PackageNotFoundError:
            pass
    for name in installed:
        for raw in metadata.requires(name) or []:
            requirement = Requirement(raw)
            if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
                continue
            try:
                found = metadata.version(requirement.name)
                if requirement.specifier and not requirement.specifier.contains(
                    found, prereleases=True
                ):
                    errors.append(f"{name} requires {requirement}, installed {found}")
            except metadata.PackageNotFoundError:
                errors.append(f"{name} requires missing {requirement}")
    return dict(pins_checked=len(pins), versions=installed, errors=sorted(set(errors)))


def preflight(root, *, output=None, cuda=True):
    """No model downloads. CPU flag is for unit/metadata checks only."""
    _, models, environment = contract(root)
    report = dependency_report(root, environment)
    errors = report["errors"]
    actual = platform.python_version()
    report.update(
        python=actual, executable=sys.executable, platform=platform.platform()
    )
    if actual != environment["python_version"]:
        errors.append(
            f"Python: expected {environment['python_version']}, running {actual} at {sys.executable}"
        )
    if cuda and os.environ.get("USE_HUB_KERNELS") != environment["use_hub_kernels"]:
        errors.append(
            "USE_HUB_KERNELS=0 must disable remote kernels for both generator and encoder"
        )
    try:
        from transformers import (
            AutoModel,
            AutoTokenizer,
            Qwen3_5ForCausalLM,
            Qwen3Model,
        )

        report["model_imports"] = [
            c.__name__
            for c in (AutoModel, AutoTokenizer, Qwen3_5ForCausalLM, Qwen3Model)
        ]
        report["models"] = models
    except Exception as exc:
        errors.append(f"Model architecture/tokenizer import: {exc!r}")
    if cuda:
        if (
            platform.system().lower() != environment["platform"]
            or platform.machine() != environment["machine"]
        ):
            errors.append("Target platform requires Linux x86_64")
        if (
            os.environ.get("CUBLAS_WORKSPACE_CONFIG")
            != environment["cublas_workspace_config"]
        ):
            errors.append(
                "CUBLAS_WORKSPACE_CONFIG must be set before launching Python/CUDA"
            )
        try:
            import torch

            if not torch.cuda.is_available():
                errors.append("CUDA unavailable; enable Kaggle GPU")
            else:
                capability = list(torch.cuda.get_device_capability(0))
                props = torch.cuda.get_device_properties(0)
                report["cuda"] = dict(
                    runtime=torch.version.cuda,
                    name=props.name,
                    capability=capability,
                    total_memory_bytes=props.total_memory,
                    compiled_architectures=torch.cuda.get_arch_list(),
                    device=0,
                )
                if capability < environment["minimum_compute_capability"]:
                    errors.append(f"Unsupported compute capability: {capability}")
                if capability == [7, 5] and "sm_75" not in torch.cuda.get_arch_list():
                    errors.append("PyTorch wheel lacks T4 sm_75 support")
                if props.total_memory < environment["minimum_gpu_gib"] * 2**30:
                    errors.append(
                        "Insufficient GPU memory for registered unquantized FP16 smoke"
                    )
        except Exception as exc:
            errors.append(f"CUDA preflight: {exc!r}")
    report["status"] = "failed" if errors else "passed"
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n")
    if errors:
        raise ValueError("Environment preflight failed:\n- " + "\n- ".join(errors))
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = preflight(args.root, output=args.output)
    print(
        f"Environment preflight passed: {result['pins_checked']} pins; Python {result['python']}; CUDA device0"
    )
