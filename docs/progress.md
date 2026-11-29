# Progress log

Dates and statuses are real; this file is the work queue record, not a report.

## 2026-11-29 — Day 1 (increment 1: repository skeleton)

Status: done (agent run)

- Replaced placeholder `pyproject.toml`: removed a bogus `calibrated-ml`
  dependency and heavyweight ML deps from core install (now optional extras:
  `ml`, `web`, `db`), kept dev toolchain.
- Added `libs/common/logtriage_common/events.py`: canonical event identity
  (SHA-256 over device-separated fields), timestamp normalization to UTC,
  validation rules. Unit tests cover determinism, delimiter ambiguity, timezone
  normalization, duplicates, and invalid inputs.
- Added AGENTS.md, MIT LICENSE, Makefile (`lint`/`test`/`check`), GitHub Actions
  CI (lint + unit tests on pushes to agent/logtriage and PRs), `docs/spec.md`
  summarizing targets vs measurements, this progress log.
- First agent run on this date was blocked: Z.ai returned HTTP 429 after bounded
  retries; no code was written in that run.
- Second agent run on this date: the previous run's saved work was verified and
  completed. Removed stale `tests/unit/test_event_id.py.tmp_imports`. All 10 unit
  tests pass (`pytest`: deterministic id, duplicates, device separation, delimiter
  ambiguity, UTC/offset/naive timezone normalization, invalid inputs, validation
  limits). `ruff check`, `ruff format --check` and `mypy --strict` are clean.

## 2026-11-29 — Day 1 (increment 2: event schema, done)

Status: done (agent run). Note: the spec's "common settings" piece (Pydantic
Settings object) is still pending and belongs to the next increment together
with the compose file and Alembic schema.

Next (increment 3): compose definition (Postgres 16, Redis, Jaeger) and Alembic
schema for all tables, validated in CI.
