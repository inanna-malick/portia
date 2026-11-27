"""File entry point used by portia-lab trace."""
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from inkling_lab.trace_queries import main

    raise SystemExit(main())
