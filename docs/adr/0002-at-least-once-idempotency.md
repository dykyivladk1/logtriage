# ADR 2: At-least-once delivery + idempotency instead of exactly-once

Date: 2026-12-05 · Status: accepted · Decision owner: project

## Context

Events flow ingest → parser → classifier → incident worker. Failures we must
survive: a worker killed mid-batch (the load test does exactly this), a
Postgres restart, a Redis publish that succeeds but whose caller dies before
recording success. Exactly-once delivery across a queue and a database is not
achievable without a transaction protocol (Kafka transactions spanning the DB
write are impossible; two-phase commit adds latency and a coordinator). What
the product actually requires is the observable outcome of exactly-once:
**0 lost events, 0 duplicates in the database**.

## Options considered

1. **Exactly-once protocol** — needs transactional coordination between Redis
   and Postgres; not available, not worth the complexity at this scale.
2. **At-least-once + idempotent writes** — every message may be delivered more
   than once; the database makes repeats invisible.
3. **At-most-once** — acks before committing; a crash loses the batch. Fails
   the acceptance criterion outright.

## Decision

At-least-once with idempotency enforced at every write boundary:

- **event_id = SHA-256(device_id, timestamp, raw)** (canonical, unit-tested)
  is computed at ingest, so any re-delivery of the same line carries the same
  key.
- **events**: `event_id` primary key, `INSERT ... ON CONFLICT DO NOTHING`.
- **predictions**: unique `(event_id, model_version)`.
- **Ack after commit**: a worker calls XACK only after its Postgres
  transaction has committed. A crash before ack leaves the message pending;
  XAUTOCLAIM re-delivers it to another worker, which dedupes on event_id.
- **Durable DB→stream hand-off**: a worker publishing to the next stream does
  it via a transactional outbox row committed in the same transaction as its
  result; a relay publishes and marks rows. The crash window
  "published but not marked" replays the publish, which is safe because the
  downstream consumers dedupe on event_id. (This is the gap ack-after-commit
  alone does not cover; see `libs/common/logtriage_common/outbox.py`.)
- **Duplicates injected on purpose**: the replay simulator sends ~5% duplicate
  lines; the database row count stays at the unique line count. This is the
  Weekend-1 acceptance check.

## Consequences

- (+) No protocol changes on failure; retries are always safe.
- (+) Observable goal is testable: count rows, not deliveries.
- (−) Some wasted work on re-delivery (re-parse, re-classify). Accepted:
  bounded by XAUTOCLAIM idle time (60 s) and message batch size (≤ 100).
- (−) event_id must be truly canonical (whitespace, timezone, delimiter rules
  are tested in `tests/unit/test_event_id.py`); a weak canonicalization would
  silently split one logical event into two.
- (−) Non-idempotent side effects (LLM calls) need their own cache keyed by
  template + model version, not by delivery count (ADR 4).
