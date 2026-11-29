# Spec (product requirements)

This is the authoritative product specification supplied by the owner on
2026-11-29. Everything here is a **requirement or target**, not a measured result.
Measured numbers will appear only in `reports/eval.md` and `reports/load.md`,
produced from real runs.

*(Full spec text lives in the repository history / owner's brief; the sections
below summarize the parts that constrain day-to-day work. Consult the brief for
the complete table-level detail.)*

## What LogTriage must prove

- Distributed backend: queue, independent workers, retries, idempotency, DLQ.
- ML judgment: scikit-learn baseline, embeddings, LLM compared on the same test
  set with cost and latency for each.
- Production habits: tests in CI, tracing, metrics, load test, deployed demo.
- Data-heavy UI: incident timeline, filters, drill-down.

## Measured targets (targets, not results)

| Criterion | Target |
|---|---|
| Data loss on full replay incl. killed worker | 0 lost, 0 duplicates |
| Throughput, laptop, 4 classifier workers | ≥ 500 logs/s |
| Ingest-to-classified p95 at 200 logs/s | < 2 s |
| Cascade macro-F1 vs LLM-only | within 2 points |
| Cascade cost vs LLM-only | < 20% |
| Coverage on core packages | ≥ 80% |

## Architecture summary

Redis Streams (consumer groups) queue; Postgres 16 shared state; Qdrant for
stage-2 kNN; one trace per line via OpenTelemetry; Docker Compose + Azure
Container Apps deploy. Event id = SHA-256(device_id + timestamp + raw line).
Incident rule: same device + template within a 10-minute window; closes after 30
minutes idle, then gets an LLM summary.

## Classification cascade

1. TF-IDF (word+char) → calibrated balanced LogisticRegression; accept at p ≥ τ1.
2. MiniLM embeddings → kNN (k=10) in Qdrant over labelled train lines; accept at
   neighbour vote share ≥ τ2.
3. OpenAI-compatible LLM (Z.ai), structured output; cached per template+model
   version; 10 s timeout, 2 retries, stage-1 fallback, circuit breaker, daily
   budget cap.

τ1/τ2 tuned on validation only. Eval compares baseline-only, embeddings-only,
LLM-only and cascade on the same time-split test set, including metrics on
unseen templates.

## Non-negotiable rules

- No log labels (including BGL's leading alert field) in model inputs.
- At-least-once delivery requires a durable DB-to-stream hand-off.
- Test set is never used for tuning or promotion.
- The LLM is mocked in unit/integration tests.
