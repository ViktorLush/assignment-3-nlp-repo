"""Atomic output registration and explicit recovery without deleting prior evidence."""

import shutil
from pathlib import Path
from uuid import uuid4

from ..data import sha256
from ..utils import read_json, utc_now
from .generation import atomic_json


def initialize_output(output, manifest, context, split_path, *, resume):
    output, split_path = Path(output), Path(split_path)
    registration = output / "experiment_manifest.json"
    context_path = output / "run_context.json"
    recovery = None
    if registration.exists():
        if not resume or read_json(registration) != manifest:
            raise ValueError(
                "Existing scientific registration differs or resume is disabled; use a new study directory"
            )
        if context_path.exists():
            previous = read_json(context_path)
            if previous["run_key"] != context["run_key"]:
                raise ValueError(
                    "Execution settings changed; use a separate output directory (scientific registration may be reused)"
                )
            if previous.get("operational") != context["operational"]:
                context["operational_history"] = previous.get(
                    "operational_history", []
                ) + [dict(at_utc=utc_now(), settings=previous.get("operational", {}))]
            else:
                context["operational_history"] = previous.get("operational_history", [])
        else:
            allowed = {
                "experiment_manifest.json",
                "cv_splits.npz",
                "initialization_recovery.json",
            }
            if any(p.name not in allowed for p in output.iterdir()):
                raise ValueError(
                    "Registration has no runtime identity but contains results; preserve it and use a separate output directory"
                )
            recovery = dict(
                reason="Interrupted initialization before runtime identity",
                at_utc=utc_now(),
            )
        target_split = output / "cv_splits.npz"
        if target_split.exists():
            if sha256(target_split) != manifest["split_sha256"]:
                raise ValueError("Copied CV folds changed")
        else:
            shutil.copyfile(split_path, target_split.with_suffix(".npz.tmp"))
            target_split.with_suffix(".npz.tmp").replace(target_split)
        atomic_json(context_path, context)
        if recovery:
            atomic_json(output / "initialization_recovery.json", recovery)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if any(output.iterdir()):
            quarantine = output.with_name(
                output.name + "-unregistered-" + uuid4().hex[:12]
            )
            output.rename(quarantine)
            recovery = dict(
                reason="Non-empty output without registration; preserved entire prior attempt",
                preserved_directory=str(quarantine),
                at_utc=utc_now(),
            )
        else:
            output.rmdir()
    staging = output.with_name("." + output.name + "-initializing-" + uuid4().hex[:12])
    staging.mkdir()
    # On interruption this staging directory survives as evidence. A subsequent
    # invocation can initialize independently without inheriting partial state.
    atomic_json(staging / "experiment_manifest.json", manifest)
    atomic_json(staging / "run_context.json", context)
    shutil.copyfile(split_path, staging / "cv_splits.npz")
    if recovery:
        atomic_json(staging / "initialization_recovery.json", recovery)
    staging.rename(output)
