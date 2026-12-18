.PHONY: help setup run test clean

VENV := .venv
PYTHON := $(VENV)/bin/python
AGENT := $(VENV)/bin/agent
PYTEST := $(VENV)/bin/pytest
PROJECT ?= .
ARGS ?=

help:
	@echo "Available targets:"
	@echo "  make setup                      Create .venv and install dependencies"
	@echo "  make run [PROJECT=.] [ARGS=...] Start the interactive CLI (loads .env)"
	@echo "  make test                       Run the pytest suite"
	@echo "  make clean                      Remove cache files"

setup:
	uv venv --python 3.13
	uv pip install -e ".[dev]"

run:
	@set -a && [ -f .env ] && . ./.env; set +a; \
	$(AGENT) --project "$(PROJECT)" $(ARGS)

test:
	$(PYTEST) -v

clean:
	rm -rf .pytest_cache
	find src tests -type d -name "__pycache__" -exec rm -rf {} +
