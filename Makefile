.PHONY: lint test check

lint:
	ruff check .
	ruff format --check .
	mypy

test:
	pytest

check: lint test
