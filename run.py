#!/usr/bin/env python3
"""Single documented entry point (NFR-02).

    python run.py all          # corpus -> ingest -> eval -> model comparison
    python run.py ingest
    python run.py ask "What is the STR filing deadline?"
    python run.py retrieve "beneficial ownership threshold"
    python run.py eval
    python run.py compare
    python run.py ui

Works identically on macOS and Windows. No Docker, no external services.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make `src/` importable without requiring `pip install -e .`
_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def _check_python_version() -> None:
    major, minor = sys.version_info[:2]
    if (major, minor) < (3, 11):
        print(
            f"ERROR: Python {major}.{minor} detected. This project requires "
            "Python 3.11 or newer; 3.12.x is the tested version.\n"
            "  macOS  : brew install python@3.12\n"
            "  Windows: install Python 3.12 from python.org, then\n"
            "           py -3.12 -m venv .venv"
        )
        sys.exit(1)
    if (major, minor) >= (3, 14):
        print(
            f"WARNING: Python {major}.{minor} is newer than the tested 3.12.x. "
            "torch 2.8.0 and faiss-cpu wheels may not be available for it."
        )


if __name__ == "__main__":
    _check_python_version()
    from kyc_rag.app.cli import main

    sys.exit(main())
