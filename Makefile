PY ?= .venv/bin/python

.PHONY: install fmt lint typecheck test test-integration check bench-decode bench-schedule clean

install:            ## editable install with every extra, plus git hooks
	python3 -m venv .venv
	$(PY) -m pip install -e ".[bench,deepstream,dev]"
	.venv/bin/pre-commit install

fmt:                ## format and auto-fix
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

typecheck:
	$(PY) -m mypy

test:               ## unit tests (fast)
	$(PY) -m pytest

test-integration:   ## real MediaMTX + camera processes; needs mediamtx and ffmpeg
	$(PY) -m pytest -m integration

check: lint typecheck test  ## what CI runs first

bench-decode:       ## ingest designs vs camera count (minutes)
	scripts/bench_decode.sh

bench-schedule:     ## compute-follows-people scenarios (minutes)
	scripts/bench_schedule.sh

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov build *.egg-info
