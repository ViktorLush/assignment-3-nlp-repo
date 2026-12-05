"""Verify historical evidence against unchanged files or the recorded refactor."""

import hashlib
from pathlib import Path
from zipfile import ZipFile

from .data import sha256
from .utils import read_json


def verify_files(root: Path, expected: dict) -> dict:
    root = Path(root).resolve()
    migration_path = root / "artifacts/cleanup/manifest.json"
    migration = read_json(migration_path) if migration_path.exists() else {}
    archived = 0
    for name, digest in expected.items():
        path = Path(name)
        path = path if path.is_absolute() else root / path
        if path.is_file() and sha256(path) == digest:
            continue
        relative = str(path.relative_to(root))
        moved = migration.get("relocations", {}).get(relative)
        if moved and (root / moved).is_file() and sha256(root / moved) == digest:
            archived += 1
            continue
        change = migration.get("source_map", {}).get(relative)
        if not change:
            raise ValueError(f"Preserved file changed: {relative}")
        current = root / change["new_path"]
        if not current.is_file() or sha256(current) != change["new_sha256"]:
            raise ValueError(f"Refactored source changed after verification: {current}")
        with ZipFile(root / migration["archive"]) as archive:
            original = hashlib.sha256(archive.read(relative)).hexdigest()
        if original != digest:
            older = (
                migration.get("historical_sources", {}).get(relative, {}).get(digest)
            )
            if not older or sha256(root / older) != digest:
                raise ValueError(
                    f"Archived source does not match historical hash: {relative}"
                )
        archived += 1
    return {
        "files_checked": len(expected),
        "verified": True,
        "unchanged_in_place": len(expected) - archived,
        "archived_before_refactor": archived,
    }
