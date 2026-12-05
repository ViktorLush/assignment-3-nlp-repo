"""Create and verify the competition ZIP without running experiments."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from toxicity.submission import main

if __name__ == "__main__":
    main()
