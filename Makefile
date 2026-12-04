.PHONY: help install install-miner install-validator test test-fast lint fmt clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

install:  ## Base install: check and submit a weights file
	python -m pip install -e ".[dev]"

install-miner:  ## Feature extraction, training and upload
	python -m pip install -e ".[miner,dev]" -c constraints.txt

install-validator:  ## Everything a validator runs, at the pinned versions
	python -m pip install -e ".[validator,dev]" -c constraints.txt

test:  ## Full suite
	python -m pytest tests -q

test-fast:  ## Skip anything needing downloads or a GPU
	python -m pytest tests -q -m "not slow and not gpu"

lint:
	ruff check signet neurons scripts tests

fmt:
	ruff check --fix signet neurons scripts tests

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -exec rm -rf {} +
