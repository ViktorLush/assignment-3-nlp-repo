"""Small shared helpers for experiment records and reproducibility."""

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from threadpoolctl import threadpool_info


def read_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def fingerprint(value) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def environment() -> dict:
    packages = [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "iterative-stratification",
        "matplotlib",
        "pytest",
        "nbformat",
        "nbclient",
        "ipykernel",
    ]
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "device": "CPU",
        "threads": 1,
        "versions": {name: version(name) for name in packages},
        "threadpools": threadpool_info(),
        "nondeterminism": "Seeded split and liblinear; single-thread CPU. Floating-point/library differences may affect results on other environments.",
    }
