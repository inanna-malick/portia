"""Unit and integration tests for `inkling_lab` (`D1` & `D2` Lab Bridge)."""
from pathlib import Path
import sys

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2])
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
