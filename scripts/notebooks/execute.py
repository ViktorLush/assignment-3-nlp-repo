"""Execute every notebook cell in a fresh kernel using this Python interpreter."""

import argparse
import json
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path

import nbformat
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, default=root)
    parser.add_argument("--log", type=Path)
    parser.add_argument(
        "--timeout", type=int, default=300, help="Per-cell timeout in seconds"
    )
    args = parser.parse_args()
    args.log = args.log or root / "artifacts/notebooks" / f"{args.notebook.stem}.json"
    record = {
        "status": "running",
        "python": sys.version,
        "executable": sys.executable,
        "notebook": str(args.notebook),
        "workdir": str(args.workdir),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text(json.dumps(record, indent=2) + "\n")
    notebook = nbformat.read(args.notebook, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    try:
        with tempfile.TemporaryDirectory(prefix="assignment3-kernel-") as temporary:
            kernel_root = Path(temporary)
            spec = kernel_root / "assignment3"
            spec.mkdir()
            (spec / "kernel.json").write_text(
                json.dumps(
                    {
                        "argv": [
                            sys.executable,
                            "-m",
                            "ipykernel_launcher",
                            "-f",
                            "{connection_file}",
                        ],
                        "display_name": "Assignment 3 verification",
                        "language": "python",
                    }
                )
            )
            manager = KernelManager(
                kernel_name="assignment3",
                kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_root)]),
            )
            client = NotebookClient(
                notebook,
                km=manager,
                timeout=args.timeout,
                allow_errors=False,
                resources={"metadata": {"path": str(args.workdir)}},
            )
            client.execute(cleanup_kc=True)
        code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        if any(cell.execution_count is None for cell in code_cells):
            raise RuntimeError("Not every code cell executed")
        record.update({"status": "completed", "executed_code_cells": len(code_cells)})
        print(f"All {len(code_cells)} code cells executed successfully")
    except Exception:
        record.update({"status": "failed", "error": traceback.format_exc()})
        raise
    finally:
        nbformat.write(notebook, args.notebook)
        record["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        args.log.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
