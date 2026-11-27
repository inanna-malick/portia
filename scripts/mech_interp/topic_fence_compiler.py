#!/usr/bin/env python3
"""Thin CLI entrypoint and re-export shim for `scripts.mech_interp.topic_fence`."""
from __future__ import annotations

from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

if __package__:
    from .topic_fence import *  # noqa: F401,F403,E402
    from .topic_fence import __all__, main  # noqa: F401,E402
else:
    from mech_interp.topic_fence import *  # noqa: F401,F403,E402
    from mech_interp.topic_fence import __all__, main  # noqa: F401,E402


if __name__ == "__main__":
    sys.exit(main())
