"""Where the test workflow keeps results: in <repo>/results (next to the library folder halshield/).

Set HALSHIELD_RESULTS to use another folder.
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = Path(os.getenv("HALSHIELD_RESULTS") or REPO / "results")
THESIS = RESULTS / "thesis"
JUDGE_CACHE = RESULTS / "judge_cache.sqlite"
