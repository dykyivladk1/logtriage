.PHONY: lint format types test check eval up down migrate compose-check replay-acceptance

lint:
	ruff check .
	ruff format --check .
	mypy

format:
	ruff format .
	ruff check --fix .

types:
	mypy

test:
	pytest

check: lint test

# Eval runs need trained artifacts + the BGL file + (for real numbers) an
# LLM key; with neither, use `make eval ARGS="--mock-llm ..."` for plumbing.
eval:
	python -m ml.eval $(ARGS)

# Local stack (needs Docker on the host; CI uses service containers instead).
up:
	docker compose -f infra/docker-compose.yml up -d

down:
	docker compose -f infra/docker-compose.yml down

# Apply migrations against whatever LOGTRIAGE_DATABASE_URL points at.
migrate:
	alembic upgrade head

# CI helper: real Postgres validates the migration; this local target only
# checks that the migration script imports and matches the ORM metadata.
compose-check:
	python -m tests.unit.test_migrations

# Weekend-1 simulator acceptance (deterministic part): replay preparation
# twice, assert identical output and exactly one event id per distinct line.
replay-acceptance:
	python scripts/replay_acceptance.py
