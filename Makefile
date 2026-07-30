.PHONY: install test lint format smoke preflight

install:
	python -m pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

smoke:
	python -m deception_benchmark.cli smoke --output-dir outputs/smoke

preflight:
	python -m deception_benchmark.cli preflight --output-dir outputs/access

