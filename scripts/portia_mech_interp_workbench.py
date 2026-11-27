#!/usr/bin/env python3
"""Executable and legacy import name for the mechanistic interpretability workbench."""
from pathlib import Path
import sys

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from mech_interp import workbench

if __name__ == "__main__":
    workbench.main()
else:
    sys.modules[__name__] = workbench
