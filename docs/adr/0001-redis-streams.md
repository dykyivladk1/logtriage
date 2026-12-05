# ADR 1: Redis Streams instead of Kafka

Date: 2026-12-05 · Status: accepted · Decision owner: project

## Context

LogTriage needs a queue between ingest and the workers. Traffic targets are
modest (≥ 500 logs/s on a laptop), the deployment target is Docker Compose on
a single VM or Azure Container Apps, and the operational budget is one person
building in ~4 weekends. Kafka is the default choice for large-scale streams,
but it brings Zookeeper/KRaft, partition tuning and real memory footprint —
this VM has 458 MB RAM and Kafka does not fit alongside the services.

What the pipeline actually needs from the queue:

- Consumer groups so several workers share one stream with independent offsets.
- Acknowledgement only after the worker's Postgres transaction commits.
- Claiming messages from a crashed worker (idle > 60 s).
- Replay from any point for the load/failure tests.

## Options considered

1. **Kafka** — proven at scale, exactly-once-ish transactions, but heavy infrastructure and
memory for a single-node demo; operational cost dominates a 4-weekend project.
2. **Redis Streams (consumer groups)** — XADD/XREADGROUP/XACK/XAUTOCLAIM
   cover ack, claim and replay natively; one already-required service
   (Redis) instead of two.
3. **Postgres SKIP LOCKED queue** — simplest ops, but throughput and stream
   replay are weaker, and the spec wants a real queue for the distributed
   design story.

## Decision

Redis Streams with consumer groups, one stream per stage
(`logs.raw` → `logs.parsed` → `logs.classified`), `logs.dlq` for poison
messages. ADR 2 covers delivery semantics on top of this choice.

## Consequences

- (+) Same container already used for caching/backpressure; one fewer service.
- (+) XAUTOCLAIM gives crashed-worker recovery with two lines of code.
- (−) Redis persistence (AOF) must be enabled or an accepted event can be
  lost on Redis restart — this is a configuration requirement, checked in
  the compose file.
- (−) Redis is single-instance; HA is out of scope for this project.
- **Switching point**: when sustained throughput exceeds roughly 10k lines/s,
  per-stream lag becomes a bottleneck, or independent teams need independent
  retention per topic. The stream interface in
  `libs/common/logtriage_common/streaming.py` is the seam a Kafka adapter
  would implement (a listed stretch goal), so the rest of the code does not
  change.
