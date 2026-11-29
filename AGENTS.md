# AGENTS.md

LogTriage is a streaming log-triage pipeline: raw device logs flow through Redis
Streams, are parsed into templates, classified by a three-stage cascade
(scikit-learn baseline → embeddings kNN → LLM), grouped into incidents, and shown
on a dashboard.

## Architecture in one paragraph

Five small Python services (ingest-api, parser-worker, classifier-worker,
incident-worker, query-api) are connected only by Redis Streams; Postgres is the
only shared state. Idempotency comes from a deterministic event id
(SHA-256 of device_id + timestamp + raw line). Delivery is at-least-once with
idempotent writes, not exactly-once.

## Commands

- `make test` — unit tests, no network or external services (LLM/DB/Redis are mocked).
- `make lint` — ruff + mypy.
- `make check` — both, what CI runs.
- Later: `make up`, `make eval`, `make load` (not implemented yet).

## Rules

1. Every change ships with tests that exercise behavior and failure modes. Never
   weaken or skip a test to make CI pass.
2. No real company data in the repo. BGL/HDFS samples from Loghub are synthetic
   public data; everything else stays out.
3. No secrets, API keys, model binaries, datasets or dependency folders in Git.
   Configuration comes from environment variables (Pydantic settings).
4. The LLM is a configurable OpenAI-compatible provider (Z.ai by default). Never
   require an OpenAI key; mock the provider in all tests except the offline eval job.
5. Model inputs must never contain log labels (including BGL's leading alert field).
   Thresholds are tuned on validation only; the held-out test set is for final
   reporting.
6. Never fabricate measurements. Reports (`reports/eval.md`, `reports/load.md`)
   contain only real, reproducible numbers; targets from the spec are labeled as
   targets until measured.
7. Conventional commits. One coherent, reviewable increment per change.
8. Where reports live: `reports/eval.md`, `reports/load.md`; progress notes in
   `docs/progress.md`; design decisions in `docs/adr/`.
