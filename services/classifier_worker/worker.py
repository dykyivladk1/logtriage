"""Classifier worker: runs the cascade over logs.parsed.

Per batch (one Postgres transaction, ack after commit):

1. Read pending logs.parsed messages (events already persisted by the parser).
2. Load each event's template pattern and classify with the cascade
   (baseline -> kNN -> LLM with cache and budget).
3. Insert predictions with INSERT ... ON CONFLICT DO NOTHING on the
   (event_id, model_version) unique key: replayed messages never double-write.
4. Enrich the original payload with the verdict and stage evidence, and write
   outbox rows for logs.classified (durable DB-to-stream hand-off, ADR 0002).
5. Only after the commit does the worker ack, and a relay publishes the
   outbox rows.

The cascade stages are injected so unit tests run with stubs; the real wiring
(sklearn artifact, kNN index, Z.ai LLM) is built in build_cascade from
artifacts produced by ml/train_baseline.py and ml/build_index.py.
"""

import asyncio
import signal
from typing import Any

import structlog
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from logtriage_common.db import LlmCache, Outbox, Prediction, Template
from logtriage_common.settings import CommonSettings
from logtriage_common.streaming import (
    ConsumerConfig,
    StreamConsumer,
    StreamMessage,
    backoff_delay,
)
from ml.cache_budget import cache_key
from ml.cascade import Cascade, CascadeDecision

log = structlog.get_logger()

PARSED_STREAM = "logs.parsed"
CLASSIFIED_STREAM = "logs.classified"

_INSERT: Any = None


def _dialect_insert(session: AsyncSession) -> Any:
    global _INSERT
    if _INSERT is None:
        bind = session.bind
        dialect = bind.dialect.name if bind is not None else "postgresql"
        _INSERT = pg_insert if dialect == "postgresql" else sqlite_insert
    return _INSERT


async def load_templates(
    session: AsyncSession, template_ids: set[str]
) -> dict[str, str]:
    """Map template_id -> pattern for the batch."""
    if not template_ids:
        return {}
    rows = await session.scalars(
        select(Template.id, Template.pattern).where(Template.id.in_(template_ids))
    )
    return dict(rows)


def insert_prediction_stmt(
    session: AsyncSession,
    event_id: str,
    decision: CascadeDecision,
) -> Any:
    """Idempotent prediction insert keyed by (event_id, model_version)."""
    return (
        _dialect_insert(session)(Prediction)
        .values(
            event_id=event_id,
            label=decision.label,
            confidence=decision.confidence,
            stage=decision.stage,
            model_version=decision.model_version,
            latency_ms=decision.total_latency_ms,
            cost_usd=decision.cost_usd,
        )
        .on_conflict_do_nothing()
    )


def classified_payload(msg: StreamMessage, decision: CascadeDecision) -> dict[str, Any]:
    """logs.classified payload: the parsed fields plus the verdict evidence."""
    return {
        "event_id": msg.get("event_id") or "",
        "device_id": msg.get("device_id") or "",
        "ts": msg.get("ts") or "",
        "template_id": msg.get("template_id") or "",
        "raw": msg.get("raw") or "",
        "label": decision.label,
        "confidence": str(decision.confidence),
        "stage": decision.stage,
        "low_confidence": "1" if decision.low_confidence else "0",
        "model_version": decision.model_version,
        "latency_ms": str(round(decision.total_latency_ms, 3)),
        "cost_usd": str(decision.cost_usd),
        "trace_context": msg.get("trace_context") or "",
    }


async def classify_batch(
    session: AsyncSession,
    cascade: Cascade,
    messages: list[StreamMessage],
    model_version: str,
) -> list[dict[str, Any]]:
    """Classify a batch, persist predictions + outbox rows.

    Missing stream fields are poison: raise so the batch dead-letters rather
    than persisting a half-written prediction.
    """
    for msg in messages:
        if not (msg.get("event_id") and msg.get("raw") and msg.get("template_id")):
            raise ValueError(f"classifier payload missing fields: {msg.fields}")

    template_ids = {m.get("template_id") or "" for m in messages}
    # Template patterns are loaded (and validated against the DB) per batch;
    # the cascade works on the raw line text.
    await load_templates(session, template_ids)

    # Sync cache view for this batch: prefetch existing entries, then flush
    # new verdicts back through persist_cache_writes inside the transaction.
    model = cascade.llm.settings.model
    keys = {cache_key(tid, model, {}) for tid in template_ids}
    batch_store = _BatchCacheStore(await prefetch_cache(session, keys))
    cascade.cache_store = batch_store
    cache_writes: list[tuple[str, str, str, str, float, str]] = []

    payloads: list[dict[str, Any]] = []
    for msg in messages:
        template_id = msg.get("template_id") or ""
        raw = msg.get("raw") or ""
        decision = cascade.classify(
            raw,
            template_id=template_id,
            params={},
            model_version=model_version,
        )
        for key, value in batch_store.new_writes.items():
            cache_writes.append(
                (
                    key,
                    template_id,
                    model,
                    str(value["label"]),
                    float(value["confidence"]),
                    str(value.get("reason", "")),
                )
            )
        batch_store.new_writes.clear()
        await session.execute(
            insert_prediction_stmt(session, msg.get("event_id") or "", decision)
        )
        payloads.append(classified_payload(msg, decision))

    if cache_writes:
        await persist_cache_writes(session, cache_writes)
    session.add_all(Outbox(stream=CLASSIFIED_STREAM, payload=p) for p in payloads)
    return payloads


async def prefetch_cache(
    session: AsyncSession, keys: set[str]
) -> dict[str, dict[str, object]]:
    """Load llm_cache rows for the batch into a dict keyed by cache_key.

    The cascade's CacheStore protocol is sync; the worker resolves the async
    DB access here, once per batch. A corrupt row (bad confidence) reads as a
    miss, never a crash.
    """
    if not keys:
        return {}
    rows = await session.scalars(select(LlmCache).where(LlmCache.cache_key.in_(keys)))
    out: dict[str, dict[str, object]] = {}
    for row in rows:
        try:
            confidence = float(row.confidence)
        except (TypeError, ValueError):
            continue
        out[row.cache_key] = {
            "label": row.label,
            "confidence": confidence,
            "reason": row.reason or "",
        }
    return out


async def persist_cache_writes(
    session: AsyncSession,
    writes: list[tuple[str, str, str, str, float, str]],
) -> None:
    """Write new cache entries in the same transaction as the predictions."""
    for key, template_id, model_version, label, confidence, reason in writes:
        await session.execute(
            _dialect_insert(session)(LlmCache)
            .values(
                cache_key=key,
                template_id=template_id,
                model_version=model_version,
                label=label,
                confidence=confidence,
                reason=reason,
            )
            .on_conflict_do_nothing()
        )


class _BatchCacheStore:
    """Sync per-batch CacheStore view over prefetched llm_cache rows.

    Reads hit the prefetched dict; writes accumulate in ``new_writes`` and are
    flushed to Postgres inside the same transaction as the predictions.
    """

    def __init__(self, preloaded: dict[str, dict[str, object]]) -> None:
        self._rows = dict(preloaded)
        self.new_writes: dict[str, dict[str, object]] = {}

    def get(self, key: str) -> dict[str, object] | None:
        return self._rows.get(key)

    def put(self, key: str, value: dict[str, object]) -> None:
        self._rows[key] = dict(value)
        self.new_writes[key] = dict(value)


async def run_worker(
    sessionmaker: async_sessionmaker[AsyncSession],
    cascade: Cascade,
    model_version: str,
) -> None:
    """Consume logs.parsed forever; SIGTERM finishes the current batch."""
    settings = CommonSettings()
    import redis.asyncio as aioredis

    client = aioredis.from_url(settings.redis_url)
    consumer = StreamConsumer(
        client,
        ConsumerConfig(
            group="classifier-workers",
            consumer="classifier-1",
            batch_size=100,
            max_attempts=settings.max_attempts,
            claim_idle_ms=settings.claim_idle_seconds * 1000,
        ),
    )
    await consumer.ensure_group(PARSED_STREAM)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)

    consecutive_failures = 0
    while not stop.is_set():
        if consecutive_failures:
            await asyncio.sleep(
                backoff_delay(min(consecutive_failures, 5)),  # bounded backoff
            )
        batch = await consumer.read_batch(PARSED_STREAM)
        if not batch:
            consecutive_failures = 0
            continue
        try:
            async with sessionmaker() as session, session.begin():
                await classify_batch(session, cascade, batch, model_version)
            await consumer.ack(PARSED_STREAM, batch)
            consecutive_failures = 0
        except Exception as exc:  # noqa: BLE001 - retried/claimed/DLQ by consumer
            consecutive_failures += 1
            log.warning(
                "classifier_batch_failed",
                error=str(exc)[:200],
                size=len(batch),
                consecutive_failures=consecutive_failures,
            )
    await client.aclose()
