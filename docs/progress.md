# Progress log

Dates and statuses are real; this file is the work queue record, not a report.

## 2026-11-29 — Day 1 (increment 1: repository skeleton)

Status: done (agent run)

- Replaced placeholder `pyproject.toml`: removed a bogus `calibrated-ml`
  dependency and heavyweight ML deps from core install (now optional extras:
  `ml`, `web`, `db`), kept dev toolchain.
- Added `libs/common/logtriage_common/__init__.py`: canonical event identity
  (SHA-256 over device-separated fields), timestamp normalization to UTC,
  validation rules. Unit tests cover determinism, delimiter ambiguity, timezone
  normalization, duplicates, and invalid inputs.
- Added AGENTS.md, MIT LICENSE, Makefile (`lint`/`test`/`check`), GitHub Actions
  CI (lint + unit tests on pushes to agent/logtriage and PRs), `docs/spec.md`
  summarizing targets vs measurements, this progress log.
- First agent run on this date was blocked: Z.ai returned HTTP 429 after bounded
  retries; its uncommitted pyproject was preserved.
- Second agent run on this date: the previous run's saved work was verified and
  completed. Removed stale `tests/unit/test_event_id.py.tmp_imports`. All 10 unit
  tests pass (`pytest`: deterministic id, duplicates, device separation, delimiter
  ambiguity, UTC/offset/naive timezone normalization, invalid inputs, validation
  limits). `ruff check` and `ruff format --check` passed locally. The first CI run then exposed a missing PEP 561 marker; the setup follow-up adds `py.typed` and reruns types before pushing.

## 2026-11-30 — Day 2 (increment 2: event schema + common settings)

Status: implemented and verified locally; controller publication pending

- Split `logtriage_common` into `identity.py`, `schemas.py`, `settings.py`;
  package re-exports kept stable.
- Acted on the operator note: `compute_event_id` now hashes the *stripped*
  device id returned by `validate_device_id`, so `"node-1 "` and `"node-1"`
  produce one event id; whitespace identity is covered by a dedicated test.
- Added Pydantic v2 wire schemas: `LogLineInput`, `LogBatchInput` (cap 500,
  `extra="forbid"`), `LogBatchResponse` with per-line `RejectedLine` reasons,
  `StreamEvent` (with trace-context field for later OTel propagation), and
  `split_batch` for per-line validation with rejection indices.
- Added `CommonSettings` (pydantic-settings, `LOGTRIAGE_` env prefix): Redis,
  Postgres URLs, batch cap, stream backpressure limit, static API key,
  retry/DLQ knobs.
- Tests: 17 passing — event identity (determinism, duplicates, delimiter
  ambiguity, timezone normalization, whitespace-stable device id, malformed
  inputs) and schemas/settings (event-id consistency with identity module,
  per-line rejection indices, batch cap, env override). Lint, format and
  strict mypy clean locally. The agent stopped at its token safety limit before
  publication; the controller independently verified all 17 tests, lint, format
  and types. CI must be checked after publication.

## Remaining work

Next: increment 3 — Docker Compose (Postgres 16, Redis, Jaeger) and Alembic
schema for events/templates/predictions/incidents/feedback/llm_cache with
indexes, migrations validated in CI. No streaming, model, throughput or
deployed-demo targets have been measured yet.

Setup review also removed accidentally staged Python bytecode. Generated files remain ignored locally and in the repository.

CI path fix: mypy now checks the source directory explicitly, so a clean runner does not depend on editable-install package discovery.

Editable imports: the Hatch development source directory is explicit, and CI invokes pip/tools through the selected Python and checks the installed import before tests.
