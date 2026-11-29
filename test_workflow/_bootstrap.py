"""Make `import halshield` work from a checkout even before `pip install -e .` (adds halshield/src to sys.path)."""

from __future__ import annotations

import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[1] / "halshield" / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
