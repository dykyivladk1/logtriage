"""Parser worker: Drain3 template mining and idempotent event persistence.

Reads logs.raw, mines templates, writes events + templates + outbox rows to
logs.parsed in ONE Postgres transaction, and only then acks (ack-after-commit;
the outbox relay publishes to the stream, covering the DB-to-Redis boundary
per ADR 0002). Replayed messages are safe: ON CONFLICT DO NOTHING on event_id,
template counts only bumped for newly inserted events, and downstream
consumers dedupe on event_id.

The loop lives in logtriage_common.runner: graceful shutdown (SIGTERM
finishes the current batch, acks it, drains the outbox), periodic XAUTOCLAIM
recovery of crashed peers, backoff between failed batches.
"""

import asyncio
import signal
from datetime import datetime
from typing import Any

import structlog
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from logtriage_common.db import Event, Outbox, Template
from logtriage_common.runner import run_worker_loop
from logtriage_common.settings import CommonSettings
from logtriage_common.streaming import (
    ConsumerConfig,
    StreamConsumer,
    StreamMessage,
)
from services.parser_worker.parser import new_template_miner, parse_line

log = structlog.get_logger()

RAW_STREAM = "logs.raw"
PARSED_STREAM = "logs.parsed"

# ON CONFLICT DO NOTHING is dialect-specific; persist_batch selects the dialect
# from the session's bind (postgresql in prod, sqlite in unit tests).
_PG_INSERT = pg_insert
_SQLITE_INSERT = sqlite_insert
_INSERT: Any = None


def parse_ts(value: str) -> datetime:
    """Parse the stream's normalized ISO-8601 UTC timestamp to a datetime."""
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _on_conflict_insert(model: Any, values: dict[str, Any]) -> Any:
    """Dialect-aware INSERT ... ON CONFLICT DO NOTHING (PG and sqlite)."""
    return _INSERT(model).values(**values).on_conflict_do_nothing()


async def _insert_event(session: AsyncSession, values: dict[str, Any]) -> Any:
    """INSERT ... ON CONFLICT DO NOTHING on event_id."""
    return await session.execute(_on_conflict_insert(Event, values))


async def persist_batch(
    session: AsyncSession, miner: Any, messages: list[StreamMessage]
) -> list[dict[str, Any]]:
    """Mine and persist one batch; returns outbox payloads to publish.

    Everything happens in the caller's transaction. New events bump template
    counts; duplicates (replayed messages) change nothing downstream of the
    event_id conflict.
    """
    parsed_stream_payloads: list[dict[str, Any]] = []
    template_patterns: dict[str, str] = {}
    counts: dict[str, int] = {}

    global _INSERT
    bind = session.bind
    bind_dialect = bind.dialect.name if bind is not None else "postgresql"
    _INSERT = _PG_INSERT if bind_dialect == "postgresql" else _SQLITE_INSERT

    for msg in messages:
        event_id = msg.get("event_id")
        raw = msg.get("raw")
        device_id = msg.get("device_id")
        ts = msg.get("ts")
        if not (event_id and raw and device_id and ts):
            # Malformed stream payload: poison message, raise so it dead-letters.
            raise ValueError(f"stream payload missing fields: {msg.fields}")
        template_id, pattern, params = parse_line(miner, raw)
        template_patterns[template_id] = pattern
        result = await _insert_event(
            session,
            {
                "event_id": event_id,
                "device_id": device_id,
                "ts": parse_ts(ts),
                "raw": raw,
                "template_id": template_id,
                "params": params,
            },
        )
        inserted = result.rowcount or 0
        if inserted:
            counts[template_id] = counts.get(template_id, 0) + 1
            parsed_stream_payloads.append(
                {
                    "event_id": event_id,
                    "device_id": device_id,
                    "ts": ts,
                    "template_id": template_id,
                    "raw": raw,
                    "trace_context": msg.get("trace_context"),
                }
            )

    for template_id, pattern in template_patterns.items():
        bump = counts.get(template_id, 0)
        stmt = (
            _INSERT(Template)
            .values(id=template_id, pattern=pattern, count=bump)
            .on_conflict_do_update(
                index_elements=["id"],
                set_={"count": Template.count + bump},
            )
        )
        await session.execute(stmt)

    if parsed_stream_payloads:
        session.add_all(
            Outbox(stream=PARSED_STREAM, payload=p) for p in parsed_stream_payloads
        )
    return parsed_stream_payloads


def make_parser_handler(
    sessionmaker: async_sessionmaker[AsyncSession], miner: Any
) -> Any:
    """Batch handler: one transaction, ack-after-commit is the consumer's job."""

    async def handle_batch(messages: list[StreamMessage]) -> None:
        async with sessionmaker() as session, session.begin():
            await persist_batch(session, miner, messages)

    return handle_batch


async def run_worker(sessionmaker: async_sessionmaker[AsyncSession]) -> None:
    """Consume logs.raw until SIGTERM/SIGINT, then drain and exit."""
    settings = CommonSettings()
    import redis.asyncio as aioredis

    client = aioredis.from_url(settings.redis_url)
    consumer = StreamConsumer(
        client,
        ConsumerConfig(
            group="parser-workers",
            consumer="parser-1",
            batch_size=100,
            max_attempts=settings.max_attempts,
            claim_idle_ms=settings.claim_idle_seconds * 1000,
        ),
    )
    await consumer.ensure_group(RAW_STREAM)
    miner = new_template_miner()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)

    await run_worker_loop(
        consumer,
        RAW_STREAM,
        make_parser_handler(sessionmaker, miner),
        sessionmaker,
        client,
        stop,
        consumer_name="parser-worker",
    )
    await client.aclose()
