#!/usr/bin/env bash
# macOS / Linux convenience launcher.
#   ./scripts/run.sh setup     create the venv and install dependencies
#   ./scripts/run.sh all       run the full pipeline
#   ./scripts/run.sh test      run the test suite
#   ./scripts/run.sh <cmd> ... pass anything else straight to run.py
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
VENV="$ROOT/.venv"

find_python() {
  for candidate in python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      if "$candidate" -c 'import sys; sys.exit(0 if sys.version_info[:2] >= (3,11) else 1)'; then
        echo "$candidate"; return 0
      fi
    fi
  done
  echo "ERROR: Python 3.11+ not found. Install it with: brew install python@3.12" >&2
  exit 1
}

setup() {
  PY="$(find_python)"
  echo "Using interpreter: $PY ($("$PY" --version))"
  [ -d "$VENV" ] || "$PY" -m venv "$VENV"
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  python -m pip install --upgrade pip setuptools wheel
  pip install -r requirements.txt
  python -c "import torch, faiss; print('torch', torch.__version__); print('faiss ok')"
  if [ ! -f "$ROOT/.env" ]; then
    cp "$ROOT/.env.example" "$ROOT/.env"
    echo "Created .env - add your GOOGLE_API_KEY to it."
  fi
  echo "Setup complete. Activate with: source .venv/bin/activate"
}

activate() {
  if [ -d "$VENV" ]; then
    # shellcheck disable=SC1091
    source "$VENV/bin/activate"
  else
    echo "No .venv found. Run: ./scripts/run.sh setup" >&2
    exit 1
  fi
}

case "${1:-all}" in
  setup) setup ;;
  test)  activate; shift; python -m pytest -v "$@" ;;
  *)     activate; python run.py "$@" ;;
esac
