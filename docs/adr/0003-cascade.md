# ADR 0003: Cascade instead of LLM-only

Date: 2026-12-11 · Status: Accepted

## Context

Every log line could be classified by the LLM directly. It would give the best
single-model quality, but at 500 logs/s the token bill and the latency (p95
under 2 s ingest-to-classified) are not viable, and an LLM outage would stop
triage entirely. Most BGL lines, though, are extremely predictable: a few
hundred templates cover nearly all traffic, so cheap models should decide the
overwhelming majority.

## Options

1. **LLM-only.** Best per-line quality, no training. Cost scales linearly with
   volume; latency and availability depend on the provider.
2. **Baseline only (TF-IDF + logistic regression).** Microseconds, free, but
   the eval will show where calibration confidence drops on rare classes.
3. **Three-stage cascade** (baseline -> embeddings kNN -> LLM), each stage
   accepting when it is confident enough (tau1, tau2 tuned on validation).

## Decision

Option 3. Each line goes to the cheapest stage that is confident enough; the
LLM only sees what both cheap stages cannot decide, and stage-2 neighbours are
used as few-shot examples in the stage-3 prompt. When stage 3 is unavailable
(outage, open breaker, budget cap reached), the line falls back to the stage-1
label with `low_confidence=true` — triage never stalls.

## Consequences

- Cost and latency targets become measurable tradeoffs: the eval reports
  macro-F1, cost per 1,000 lines and stage shares for all four approaches
  (baseline, embeddings, LLM-only, cascade) on the same rows, and the tau
  sweep picks the cheapest point within 2 F1 points of LLM-only.
- Thresholds are a product decision, tuned on validation only; the held-out
  test set never tunes tau1/tau2.
- Two failure modes need guards: a wrong-but-confident cheap answer (mitigated
  by calibration and the fallback flag) and cache poisoning from a bad LLM
  answer (see ADR 0004: only successful verdicts are cached).
- The pipeline degrades gracefully instead of stopping: stage-3 failures never
  block or lose a line.
