"""Unit tests for the shared shutdown-aware worker runner.

Uses the same in-memory FakeRedis double as the streaming tests plus sqlite
sessions, so no network and no real services. Pins the loop behaviors step 18
asks for:

- a committed batch is acked and its outbox rows are relayed promptly;
- a failing batch is retried via backoff and then claimed, and the loop
  keeps running rather than crashing;
- after stop, the in-flight batch is finished, acked, and the outbox is
  drained (nothing committed to Postgres is stranded);
- XAUTOCLAIM recovery: messages pending from a dead consumer are claimed
  and processed by the loop.
"""

import asyncio
import hashlib
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from logtriage_common.db import Base, Event, Outbox
from logtriage_common.runner import run_worker_loop
from logtriage_common.streaming import ConsumerConfig, StreamConsumer, StreamMessage
from services.parser_worker import worker as parser_worker
from services.parser_worker.parser import new_template_miner


class FakeRedis:
    """Same double as test_streaming.FakeRedis, trimmed to what the loop uses."""

    def __init__(self) -> None:
        self.streams: dict[str, list[tuple[bytes, dict[bytes, bytes]]]] = {}
        self.pending: dict[str, list[bytes]] = {}
        self.groups: set[tuple[str, str]] = set()
        self.entries_read = 0

    async def xadd(self, key: str, fields: dict[str, Any]) -> bytes:
        msg_id = f"{len(self.streams.setdefault(key, [])) + 1}-0".encode()
        encoded = {
            k.encode() if isinstance(k, str) else k: (
                v.encode() if isinstance(v, str) else v
            )
            for k, v in fields.items()
        }
        self.streams[key].append((msg_id, encoded))
        return msg_id

    async def xgroup_create(
        self, key: str, group: str, id: str = "0", mkstream: bool = False
    ) -> None:
        if (key, group) not in self.groups:
            self.groups.add((key, group))
            self.pending.setdefault(key, [])

    async def xreadgroup(
        self,
        group: str,
        consumer: str,
        streams: dict[str, str],
        count: int = 10,
        block: int = 0,
    ) -> list[tuple[str, list[tuple[bytes, dict[bytes, bytes]]]]]:
        out: list[tuple[str, list[tuple[bytes, dict[bytes, bytes]]]]] = []
        for key, _ in streams.items():
            entries = self.streams.get(key, [])
            take = entries[self.entries_read : self.entries_read + count]
            if take:
                self.pending.setdefault(key, []).extend(m for m, _ in take)
                out.append((key, take))
                self.entries_read += len(take)
        return out

    async def xack(self, key: str, group: str, *ids: bytes) -> int:
        acked = self.pending.get(key, [])
        self.pending[key] = [m for m in acked if m not in ids]
        return len(ids)

    async def xautoclaim(
        self,
        key: str,
        group: str,
        consumer: str,
        min_idle_time: int,
        start_id: bytes = b"0-0",
        count: int = 10,
    ) -> tuple[bytes, list[tuple[bytes, dict[bytes, bytes]]], list[bytes]]:
        pending = self.pending.get(key, [])
        entries = dict(self.streams.get(key, []))
        claimed = [(m, entries[m]) for m in pending[:count] if m in entries]
        return b"0-0", claimed, []

    def pending_count(self, key: str) -> int:
        return len(self.pending.get(key, []))


def event_fields(i: int) -> dict[str, str]:
    raw = f"connection refused to {8000 + i}"
    return {
        "event_id": hashlib.sha256(str(i).encode()).hexdigest(),
        "device_id": "node-1",
        "ts": "2026-01-02T03:04:05.000000Z",
        "raw": raw,
    }


@pytest.fixture
async def sessionmaker() -> Any:
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


def make_consumer(client: FakeRedis, name: str = "c1") -> StreamConsumer:
    return StreamConsumer(
        client,
        ConsumerConfig(
            group="parser-workers",
            consumer=name,
            batch_size=10,
            claim_idle_ms=1,
        ),
    )


async def seed(client: FakeRedis, ids: list[int]) -> None:
    for i in ids:
        await client.xadd("logs.raw", event_fields(i))


@pytest.mark.unit
async def test_loop_processes_acks_and_relays(sessionmaker: Any) -> None:
    client = FakeRedis()
    await seed(client, [1, 2, 3])
    stop = asyncio.Event()
    handled = 0

    async def handler(batch: list[StreamMessage]) -> None:
        nonlocal handled
        handled += len(batch)
        async with sessionmaker() as session, session.begin():
            await parser_worker.persist_batch(session, new_template_miner(), batch)
        if handled >= 3:
            stop.set()

    processed = await run_worker_loop(
        make_consumer(client),
        "logs.raw",
        handler,
        sessionmaker,
        client,
        stop,
        consumer_name="test-loop",
    )
    assert processed >= 1
    assert client.pending_count("logs.raw") == 0
    assert len(client.streams["logs.parsed"]) == 3  # relayed downstream
    async with sessionmaker() as session:
        stranded = (
            await session.scalars(select(Outbox).where(Outbox.relayed_at.is_(None)))
        ).all()
        assert stranded == []
        assert (await session.scalar(select(Event.event_id))) is not None


@pytest.mark.unit
async def test_failing_batch_retries_via_claim_then_recovers(
    sessionmaker: Any,
) -> None:
    """Transient failure: batch stays pending, the loop keeps going, and the
    claim pass redoes the work once the handler recovers."""
    client = FakeRedis()
    await seed(client, [1])
    stop = asyncio.Event()
    attempts = 0

    async def handler(batch: list[StreamMessage]) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("db down")
        async with sessionmaker() as session, session.begin():
            await parser_worker.persist_batch(session, new_template_miner(), batch)
        stop.set()

    processed = await run_worker_loop(
        make_consumer(client),
        "logs.raw",
        handler,
        sessionmaker,
        client,
        stop,
        consumer_name="test-loop",
    )
    assert attempts == 2
    assert client.pending_count("logs.raw") == 0
    assert len(client.streams["logs.parsed"]) == 1
    # processed counts only fully successful batches
    assert processed == 1


@pytest.mark.unit
async def test_graceful_stop_drains_outbox_after_inflight_batch(
    sessionmaker: Any,
) -> None:
    """Stop is set while a batch is in flight: the loop finishes it, acks it,
    and the shutdown drain publishes the outbox rows before returning."""
    client = FakeRedis()
    await seed(client, [7])
    stop = asyncio.Event()

    async def handler(batch: list[StreamMessage]) -> None:
        async with sessionmaker() as session, session.begin():
            await parser_worker.persist_batch(session, new_template_miner(), batch)
        stop.set()  # stop arrives mid-flight

    processed = await run_worker_loop(
        make_consumer(client),
        "logs.raw",
        handler,
        sessionmaker,
        client,
        stop,
        consumer_name="test-loop",
    )
    assert processed == 1
    assert client.pending_count("logs.raw") == 0  # acked, not abandoned
    assert len(client.streams["logs.parsed"]) == 1  # drained on shutdown
    async with sessionmaker() as session:
        stranded = (
            await session.scalars(select(Outbox).where(Outbox.relayed_at.is_(None)))
        ).all()
    assert stranded == []


@pytest.mark.unit
async def test_loop_creates_consumer_group_before_reading(sessionmaker: Any) -> None:
    """run_worker_loop must ensure the group exists: real Redis answers NOGROUP
    to XREADGROUP/XAUTOCLAIM on a missing group, which unit fakes do not
    simulate. The loop creates it even when the caller never called
    ensure_group (regression for the CI integration failure)."""
    client = FakeRedis()
    await seed(client, [9])
    consumer = make_consumer(client, name="c1")
    assert ("logs.raw", "parser-workers") not in client.groups

    stop = asyncio.Event()

    async def handler(batch: list[StreamMessage]) -> None:
        async with sessionmaker() as session, session.begin():
            await parser_worker.persist_batch(session, new_template_miner(), batch)
        stop.set()

    processed = await run_worker_loop(
        consumer,
        "logs.raw",
        handler,
        sessionmaker,
        client,
        stop,
        consumer_name="test-loop",
    )
    assert ("logs.raw", "parser-workers") in client.groups
    assert processed == 1
    assert client.pending_count("logs.raw") == 0


@pytest.mark.unit
async def test_loop_claims_stale_pending_from_dead_consumer(
    sessionmaker: Any,
) -> None:
    """A message left pending by a crashed consumer is claimed and processed
    by the loop's recovery pass instead of being lost."""
    client = FakeRedis()
    await seed(client, [42])
    dead = make_consumer(client, name="dead-1")
    await dead.ensure_group("logs.raw")
    await dead.read_batch("logs.raw")  # pending, never acked ("crash")

    stop = asyncio.Event()
    calls = 0

    async def handler(batch: list[StreamMessage]) -> None:
        nonlocal calls
        calls += 1
        async with sessionmaker() as session, session.begin():
            await parser_worker.persist_batch(session, new_template_miner(), batch)
        stop.set()

    await run_worker_loop(
        make_consumer(client, name="recovery-1"),
        "logs.raw",
        handler,
        sessionmaker,
        client,
        stop,
        consumer_name="test-loop",
    )
    assert calls == 1
    assert client.pending_count("logs.raw") == 0
    assert len(client.streams["logs.parsed"]) == 1
