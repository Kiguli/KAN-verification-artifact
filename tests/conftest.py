"""Put the package root on the path so `pytest` works from anywhere.

Without this, running `pytest <checkout>/tests` from the repository root fails
at collection with `ModuleNotFoundError: kanverify` -- the package is only
importable when the working directory happens to be `<checkout>/`. Installing
with `pip install -e .` also fixes it; this makes the uninstalled checkout work
too.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
