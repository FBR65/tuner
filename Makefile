.PHONY: help install test lint types cov mutate audit secrets gauntlet smoke serve

help:
	@echo "install  - uv sync (dev group)"
	@echo "test     - pytest (random order)"
	@echo "lint     - ruff check + format --check"
	@echo "types    - mypy tuner"
	@echo "cov      - pytest with branch coverage"
	@echo "mutate   - 6 manual mutants, all must be killed"
	@echo "audit    - pip-audit over the resolved environment"
	@echo "secrets  - scan tracked files for credentials"
	@echo "gauntlet - all of the above, in order"
	@echo "smoke    - real 60-step run on Qwen3-0.6B with sample data"

install:
	uv sync --group dev

test:
	uv run pytest -q

lint:
	uv run ruff check tuner tests
	uv run ruff format --check tuner tests

types:
	uv run mypy tuner

cov:
	uv run pytest -q --cov=tuner --cov-branch --cov-report=term-missing

mutate:
	uv run python tools/mutate.py

audit:
	uv run --with pip-audit pip-audit --progress-spinner off

secrets:
	uv run python tools/secrets.py

gauntlet: lint types test cov mutate audit secrets
	@echo "gauntlet: all layers passed"

smoke:
	uv run python -m tuner train --model Qwen/Qwen3-0.6B --data data/santa.jsonl \
	  --eval data/santa_eval.jsonl --out runs/smoke --steps 60 --lr 2e-4 --seq-len 256

serve:
	uv run python -m tuner serve --port 8000
