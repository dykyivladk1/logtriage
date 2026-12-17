"""Integration failure tests: killed worker, Postgres interruption, graceful
shutdown drain.

These run ONLY in CI (the workflow sets LOGTRIAGE_INTEGRATION=1 and provides
real Postgres + Redis services); locally they skip so the 458 MB VM is
unaffected. The cascade uses stub stages, so no ML download or LLM network
call happens here.

Failure cases covered (spec reliability rules and load-test table):

- worker crash mid-run: a consumer reads but never acks; a replacement
  consumer's XAUTOCLAIM takes over the pending messages and processing
  completes with the full row count (at-least-once; idempotent inserts keep
  duplicates out).
- Postgres interruption: a failing batch stays pending (no ack, no DLQ on
  the first failure), is claimed after recovery and commits exactly once.
- graceful shutdown: run_worker_loop with a pre-set stop event still drains
  the transactional outbox, so committed rows reach the downstream stream
  and nothing is stranded in Postgres.
"""

import asyncio
import hashlib
import os
from typing import Any

import numpy as np
import pytest
import redis.asyncio as aioredis
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from logtriage_common.db import Base, Event, Outbox
from logtriage_common.outbox import OutboxRelay
from logtriage_common.streaming import ConsumerConfig, StreamConsumer, StreamMessage
from ml.cache_budget import Budget, BudgetSettings
from ml.cascade import Cascade
from ml.embeddings import KnnIndex
from ml.llm import Stage3Result
from services import classifier_worker
from services.parser_worker import worker as parser_worker
from services.parser_worker.parser import new_template_miner

INTEGRATION = os.environ.get("LOGTRIAGE_INTEGRATION") == "1"

pytestmark = pytest.mark.skipif(
    not INTEGRATION, reason="integration tests run in CI only"
)

REDIS_URL = os.environ.get("LOGTRIAGE_REDIS_URL", "redis://localhost:6379/1")
DATABASE_URL = os.environ.get(
    "LOGTRIAGE_DATABASE_URL",
    "postgresql+asyncpg://logtriage:logtriage@localhost:5432/logtriage",
)


def event_fields(i: int, device: str = "node-1") -> dict[str, str]:
    raw = f"connection refused to {8000 + i}"
    return {
        "event_id": hashlib.sha256(f"{device}:{i}".encode()).hexdigest(),
        "device_id": device,
        "ts": "2026-01-02T03:04:05.000000Z",
        "raw": raw,
    }


def _msgs(ids: list[int]) -> list[StreamMessage]:
    return [
        StreamMessage(
            stream="logs.raw", msg_id=f"0-{i}".encode(), fields=event_fields(i)
        )
        for i in ids
    ]


async def _xadd_raw(client: Any, msgs: list[StreamMessage]) -> None:
    for m in msgs:
        await client.xadd("logs.raw", m.fields)


async def _claim_eventually(
    consumer: StreamConsumer, stream: str
) -> list[StreamMessage]:
    """Claim stale messages, retrying briefly until the pending list yields."""
    claimed: list[StreamMessage] = []
    for _ in range(10):
        claimed = await consumer.claim_stale(stream)
        if claimed:
            return claimed
        await asyncio.sleep(0.05)
    return claimed


@pytest.fixture
async def redis_client() -> Any:
    client = aioredis.from_url(REDIS_URL)
    try:
        await client.ping()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"redis unavailable: {exc}")
    await client.flushdb()
    yield client
    await client.flushdb()
    await client.aclose()


@pytest.fixture
async def sessionmaker() -> Any:
    engine = create_async_engine(DATABASE_URL)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
            await conn.run_sync(Base.metadata.create_all)
    except Exception as exc:  # noqa: BLE001
        await engine.dispose()
        pytest.skip(f"postgres unavailable: {exc}")
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.mark.asyncio
async def test_worker_crash_loses_nothing(redis_client: Any, sessionmaker: Any) -> None:
    """A consumer reads but dies before acking; a second consumer claims the
    pending messages and commits them. Row count equals unique events."""
    msgs = _msgs([1, 2, 3, 4, 5])
    await _xadd_raw(redis_client, msgs)

    crashed = StreamConsumer(
        redis_client,
        ConsumerConfig(group="parser-workers", consumer="crashed-1", batch_size=10),
    )
    await crashed.ensure_group("logs.raw")
    await crashed.read_batch("logs.raw")  # now pending, never acked

    replacement = StreamConsumer(
        redis_client,
        ConsumerConfig(
            group="parser-workers",
            consumer="replacement-1",
            batch_size=10,
            claim_idle_ms=1,
        ),
    )
    await replacement.ensure_group("logs.raw")
    claimed = await _claim_eventually(replacement, "logs.raw")
    assert claimed, "stale pending messages were never claimed"

    async with sessionmaker() as session, session.begin():
        await parser_worker.persist_batch(session, new_template_miner(), claimed)
    await replacement.ack("logs.raw", claimed)

    async with sessionmaker() as session:
        count = await session.scalar(select(func.count(Event.event_id)))
    assert count == 5

    # Relay the outbox: downstream stream gets exactly one entry per event.
    relay = OutboxRelay(sessionmaker, redis_client)
    assert await relay.relay_once(100) == 5
    assert await redis_client.xlen("logs.parsed") == 5
    # And nothing is left pending in the group.
    pending = await redis_client.xpending("logs.raw", "parser-workers")
    assert pending["pending"] == 0


@pytest.mark.asyncio
async def test_postgres_down_then_recovered(
    redis_client: Any, sessionmaker: Any
) -> None:
    """A batch that fails (DB unavailable) stays pending, is claimed after
    recovery and commits exactly once — nothing lost, nothing doubled."""
    msgs = _msgs([1, 2, 3])
    await _xadd_raw(redis_client, msgs)
    consumer = StreamConsumer(
        redis_client,
        ConsumerConfig(group="parser-workers", consumer="w1", batch_size=10),
    )
    await consumer.ensure_group("logs.raw")
    batch = await consumer.read_batch("logs.raw")

    # First attempt fails: simulate the outage by rolling back mid-transaction.
    async with sessionmaker() as session:
        try:
            async with session.begin():
                await parser_worker.persist_batch(session, new_template_miner(), batch)
                raise RuntimeError("db outage")
        except RuntimeError:
            pass

    # Failure handling: no ack, no DLQ on the first failure.
    await consumer._handle_failure("logs.raw", batch, RuntimeError("db outage"))
    async with sessionmaker() as session:
        assert (await session.scalar(select(func.count(Event.event_id)))) == 0

    consumer2 = StreamConsumer(
        redis_client,
        ConsumerConfig(
            group="parser-workers", consumer="w2", batch_size=10, claim_idle_ms=1
        ),
    )
    await consumer2.ensure_group("logs.raw")
    claimed = await _claim_eventually(consumer2, "logs.raw")
    assert claimed
    async with sessionmaker() as session, session.begin():
        await parser_worker.persist_batch(session, new_template_miner(), claimed)
    await consumer2.ack("logs.raw", claimed)

    async with sessionmaker() as session:
        assert (await session.scalar(select(func.count(Event.event_id)))) == 3
    pending = await redis_client.xpending("logs.raw", "parser-workers")
    assert pending["pending"] == 0


# --- graceful shutdown drain -------------------------------------------------


def _decode_xrange_entry(fields: Any) -> dict[str, str]:
    """redis-py returns XRANGE field sets as a list of (key, value) pairs;
    in-memory fakes returned dicts. Accept both so the assertion matches the
    real reply shape, not the fake's convenience."""
    items = fields.items() if isinstance(fields, dict) else fields
    return {
        (k.decode() if isinstance(k, bytes) else k): (
            v.decode() if isinstance(v, bytes) else v
        )
        for k, v in items
    }


class StubStage1:
    def __init__(self, label: str, confidence: float) -> None:
        self.label = label
        self.confidence = confidence

    def predict_proba_one(self, text: str) -> Any:
        return type("S1", (), {"label": self.label, "confidence": self.confidence})()


class StubEncoder:
    name = "stub"
    dim = 4

    def encode(self, texts: list[str]) -> Any:
        return np.zeros((len(texts), self.dim), dtype=np.float32)


class StubLlm:
    class _Settings:
        model = "stub-model"

    def __init__(self) -> None:
        self.settings = self._Settings()

    def classify(
        self, text: str, fallback_label: str, neighbours: Any = None
    ) -> Stage3Result:
        return Stage3Result(
            label=fallback_label,
            confidence=0.9,
            reason="stub",
            low_confidence=False,
            llm_calls=1,
            breaker_open=False,
            model_version=self.settings.model,
        )


def _stub_cascade() -> Cascade:
    vectors = np.asarray([[1.0, 0, 0, 0], [0, 1.0, 0, 0]], dtype=np.float32)
    knn = KnnIndex(vectors, ["normal", "KERN"])
    return Cascade(
        stage1=StubStage1("normal", 0.99),
        knn=knn,
        encoder=StubEncoder(),
        llm=StubLlm(),
        budget=Budget(BudgetSettings(daily_cap_usd=10.0)),
        tau1=0.9,
        tau2=0.8,
        k=2,
    )


@pytest.mark.asyncio
async def test_graceful_shutdown_drains_outbox(
    redis_client: Any, sessionmaker: Any
) -> None:
    """run_worker_loop processes one batch, then stop is raised mid-run; the
    loop finishes the batch, acks it and drains the outbox to logs.classified
    before exiting, so Postgres and Redis agree after shutdown."""
    from logtriage_common.runner import run_worker_loop
    from services.parser_worker.worker import persist_batch

    async with sessionmaker() as session, session.begin():
        await persist_batch(session, new_template_miner(), _msgs([1]))
    relay = OutboxRelay(sessionmaker, redis_client)
    assert await relay.relay_once(100) == 1  # publish logs.parsed

    stop = asyncio.Event()
    inner = classifier_worker.make_classifier_handler(
        sessionmaker, _stub_cascade(), "test-v1"
    )
    batches_seen = 0

    async def handler(messages: list[StreamMessage]) -> None:
        nonlocal batches_seen
        batches_seen += 1
        await inner(messages)
        stop.set()  # stop arrives while the batch is "in flight"

    processed = await run_worker_loop(
        StreamConsumer(
            redis_client,
            ConsumerConfig(
                group="classifier-workers", consumer="graceful-1", batch_size=10
            ),
        ),
        "logs.parsed",
        handler,
        sessionmaker,
        redis_client,
        stop,
        consumer_name="graceful-test",
    )
    assert processed == 1

    # Nothing left pending: the batch was acked after commit.
    pending = await redis_client.xpending("logs.parsed", "classifier-workers")
    assert pending["pending"] == 0

    # Shutdown drain published the prediction payload downstream (fields come
    # back as (key, value) pairs on real redis-py; decoded by the helper).
    entries = await redis_client.xrange("logs.classified")
    assert len(entries) == 1
    fields = _decode_xrange_entry(entries[0][1])
    assert fields["event_id"] == event_fields(1)["event_id"]
    assert fields["stage"] == "baseline"

    async with sessionmaker() as session:
        stranded = (
            await session.scalars(select(Outbox).where(Outbox.relayed_at.is_(None)))
        ).all()
    assert stranded == []
