# Convenience targets (macOS/Linux). Windows users: use scripts\run.bat
.PHONY: setup corpus ingest eval compare all test ui clean

PY ?= python

setup:
	./scripts/run.sh setup

corpus:
	$(PY) run.py corpus

ingest:
	$(PY) run.py ingest

eval:
	$(PY) run.py eval

compare:
	$(PY) run.py compare

all:
	$(PY) run.py all

test:
	$(PY) -m pytest -v

ui:
	$(PY) run.py ui

clean:
	rm -rf data/index logs .pytest_cache
	find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
