"""File entry point used by portia-lab trace."""
import sys
import types
from pathlib import Path

if __name__ == "__main__":
    pkg_dir = Path(__file__).resolve().parent
    scripts_dir = str(pkg_dir.parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    if "inkling_lab" not in sys.modules:
        pkg = types.ModuleType("inkling_lab")
        pkg.__path__ = [str(pkg_dir)]
        sys.modules["inkling_lab"] = pkg
    from inkling_lab.trace_queries import main

    raise SystemExit(main())
