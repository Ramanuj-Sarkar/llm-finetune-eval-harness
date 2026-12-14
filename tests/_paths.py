"""Make the repo's script folders importable (they are not packages)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

for folder in ("data", "training", "eval"):
    path = str(ROOT / folder)
    if path not in sys.path:
        sys.path.insert(0, path)
