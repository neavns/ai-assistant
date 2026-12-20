.PHONY: help setup run eval dashboard metrics test clean

VENV := .venv
PYTHON := $(VENV)/bin/python
AGENT := $(VENV)/bin/agent
AGENT_EVAL := $(PYTHON) -m agent.evals.cli
PYTEST := $(VENV)/bin/pytest
PROJECT ?= .
ARGS ?=

help:
	@echo "Available targets:"
	@echo "  make setup                      Create .venv and install dependencies"
	@echo "  make run [PROJECT=.] [ARGS=...] Start the interactive CLI (loads .env)"
	@echo "  make eval [ARGS=...]            Run predefined eval suite (loads .env)"
	@echo "  make dashboard                  Rebuild docs/index.html from .eval_results/"
	@echo "  make metrics [PROJECT=.]        Show aggregated runtime metrics from history.jsonl"
	@echo "  make test                       Run the pytest suite"
	@echo "  make clean                      Remove cache files"

setup:
	uv venv --python 3.13
	uv pip install -e ".[dev]"

run:
	@set -a && [ -f .env ] && . ./.env; set +a; \
	$(AGENT) --project "$(PROJECT)" $(ARGS)

eval:
	@set -a && [ -f .env ] && . ./.env; set +a; \
	$(AGENT_EVAL) run $(ARGS)

dashboard:
	$(AGENT_EVAL) dashboard $(ARGS)

metrics:
	$(AGENT_EVAL) metrics --project "$(PROJECT)"

test:
	$(PYTEST) -v

clean:
	rm -rf .pytest_cache
	find src tests -type d -name "__pycache__" -exec rm -rf {} +
