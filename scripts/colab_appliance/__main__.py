"""Module entrypoint for `python3 -m scripts.colab_appliance` and `python3 -m colab_appliance`."""
from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
