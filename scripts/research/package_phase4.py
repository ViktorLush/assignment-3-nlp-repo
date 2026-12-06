"""Package verified source and saved references, without weights or private data."""

import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from toxicity.phase4.configuration import contract, digest, verify_source


def package(root=ROOT, output=None):
    root = Path(root)
    cfg, _, _ = contract(root)
    manifest = verify_source(root, cfg["manifest_path"])
    output = (
        Path(output)
        if output
        else root / "artifacts/phase4/reliability_audit/phase4_source.zip"
    )
    paths = set(manifest["source_sha256"]) | set(manifest["configuration_sha256"])
    paths.update(manifest["reference_sha256"])
    paths.update(
        [
            cfg["manifest_path"],
            cfg["runtime_path"],
            cfg["source_review_path"],
            "requirements-phase4.txt",
            "requirements-phase4.lock.txt",
            "pytest.ini",
            "artifacts/phase3/cv_splits.npz",
            "artifacts/phase1/split.json",
            "notebooks/phase4_research_kaggle.ipynb",
            "AGENTS.md",
            "README.md",
        ]
    )
    # Existing read-only contract tests also verify original preservation ledgers.
    paths.update(str(p.relative_to(root)) for p in (root / "tests").glob("*.py"))
    # All saved artifacts are already in the authorized private project. The ZIP
    # includes only references required by Phase4; corpus CSVs are mounted separately.
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".zip.tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED) as z:
        for name in sorted(paths):
            data = (root / name).read_bytes()
            info = ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            z.writestr(info, data)
    temporary.replace(output)
    result = dict(
        path=str(output.relative_to(root))
        if output.is_relative_to(root)
        else str(output),
        sha256=digest(output),
        files=len(paths),
        data="Official CSVs excluded; mount train/test at configured paths",
        source_manifest_sha256=digest(root / cfg["manifest_path"]),
    )
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    package()
