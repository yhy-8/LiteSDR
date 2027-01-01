"""Package entrypoint enabling `python -m litesdr` and `./LiteSDR.sh`."""

from __future__ import annotations

from .app import main

if __name__ == "__main__":
    raise SystemExit(main())
