.PHONY: help install install-validator test test-fast lint fmt models clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

install:  ## Base install: build and commit a submission, re-score a round
	python -m pip install -e ".[dev]"

install-validator:  ## Everything a validator needs, including torch and MediaPipe
	python -m pip install -e ".[validator,dev]"

models:  ## Fetch the MediaPipe Holistic bundle used for reference keypoints
	@mkdir -p models
	./scripts/fetch_models.sh models

test:  ## Full suite
	python -m pytest tests -q

test-fast:  ## Skip anything needing downloads or containers
	python -m pytest tests -q -m "not slow and not gpu"

lint:
	ruff check signet neurons tests

fmt:
	ruff check --fix signet neurons tests

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -exec rm -rf {} +
