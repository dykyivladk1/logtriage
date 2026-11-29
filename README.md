# LogTriage

Streaming log-triage pipeline: raw device logs → Redis Streams → template parsing →
three-stage classifier cascade (scikit-learn baseline → embeddings kNN → LLM) →
incidents → dashboard.

Status: **early skeleton** (day 1 of a 30-increment plan). Nothing below is measured
yet; the targets come from the product specification and are not results.

## What exists today

- `libs/common/logtriage_common/events.py` — canonical event identity:
  `event_id = SHA-256(device_id + timestamp + raw line)`, with explicit
  normalization rules so the same line always produces the same id.
- Unit tests for the identity rules (delimiter ambiguity, timezone normalization,
  duplicates, invalid events).
- `make lint`, `make test`, and GitHub Actions running both on pushes and PRs.

## Development setup

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
make lint   # ruff + mypy
make test   # pytest (unit only, no network)
```

## Targets vs measurements

The specification sets targets (0 lost events on worker kill, ≥500 logs/s on 4
workers, p95 ingest-to-classified < 2 s, cascade within 2 macro-F1 points of
LLM-only at <20% of its cost, ≥80% coverage on core packages). These are **targets,
not results**. Real numbers will be reported in `reports/eval.md` and
`reports/load.md` once those pipelines exist, produced only from measured output.

## Product requirements

The full product specification lives in `docs/spec.md`.

## Repo layout (planned)

See `docs/spec.md` § "Repo structure and conventions". Only the pieces listed under
"What exists today" are real at this point.
