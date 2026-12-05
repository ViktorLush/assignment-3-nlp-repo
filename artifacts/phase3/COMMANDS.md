# Actual commands and execution evidence

All commands ran from the repository root on macOS, using the existing isolated Python environment. Public network/model and MPS access required authorized execution outside the sandbox. No paid compute or competition upload was used.

Environment inspection: `sysctl -n hw.memsize hw.ncpu machdep.cpu.brand_string`, `system_profiler SPDisplaysDataType`, `df -h .`, and Python `torch.backends.mps.is_available()`, `torch.cuda.is_available()`, `psutil.virtual_memory()`.

Source inspection: AGENTS.md, both PDFs extracted with `.venv/bin/python` / pypdf, both READMEs, previous implementation, Phase2 report/handoff, and prior metric/prediction artifacts. Public model metadata and README/config files were fetched with urllib from the Hugging Face model API and exact resolved revisions. Public competition metadata and the sign-in Colab page were retrieved; no private data/scoring files or leaderboard responses were requested. Copies: `sources/`.

```bash
/tmp/assignment3-phase1-clean/bin/python scripts/init_phase3.py
/tmp/assignment3-phase1-clean/bin/python -m pip install sentencepiece protobuf
/tmp/assignment3-phase1-clean/bin/python scripts/review_phase3_sources.py
PYTHONPATH=src HF_HUB_OFFLINE=1 /tmp/assignment3-phase1-clean/bin/python -m toxicity.phase3 --stage 08
PYTHONPATH=src HF_HUB_OFFLINE=1 /tmp/assignment3-phase1-clean/bin/python -m toxicity.phase3 --stage 10A
/tmp/assignment3-phase1-clean/bin/python -m pytest -q
/tmp/assignment3-phase1-clean/bin/python -m pip freeze
/tmp/assignment3-phase1-clean/bin/python -m pip check
/tmp/assignment3-phase1-clean/bin/python -m pip install --dry-run -r requirements-phase3.lock.txt
```

Pinned weights were downloaded through `huggingface_hub.snapshot_download` with the exact IDs/revisions and allow-list in `phase3_encoders.snapshot`. Only weights/config/tokenizer files were requested; downloaded-file SHA-256 values are in `sources/*_downloaded_files.json`.

EXP09 and neural smoke ran together in an actual Python heredoc:

```python
from toxicity.phase3_core import Study
from toxicity.phase3 import run_linear
from toxicity.phase3_neural import smoke
s = Study()
run_linear(s, '09')
smoke(s)
```

EXP10B through11 ran sequentially in another actual heredoc, with stdout/stderr in `EXP-10B-11.log`:

```python
from toxicity.phase3_core import Study
from toxicity.phase3_neural import run_neural_stage
s = Study()
for stage in ['10B', '10C', '11']:
    s.verify_preservation()
    run_neural_stage(s, stage)
```

Both heredocs used `PYTHONPATH=src HF_HUB_OFFLINE=1 /tmp/assignment3-phase1-clean/bin/python -` outside the sandbox for MPS. Stage-specific logs preserve actual losses/progress and numerical determinism warnings. `execution_log.json`, `configurations/`, `folds/`, `splits/`, and `training_curves/` contain machine-readable evidence. Cached results are distinguished from new fits, smoke results are not CV estimates, and no final score is inferred from progress logs.
