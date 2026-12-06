"""Unit tests for the parser worker persistence layer (sqlite).

Pins the Weekend-1 acceptance behavior at the DB level: a batch replayed
through the worker leaves exactly one event per distinct line, template counts
never double, and the outbox receives exactly one payload per NEW event (the
durable hand-off to logs.parsed per ADR 0002).
"""

import hashlib
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from logtriage_common.db import Base, Event, Outbox, Template
from logtriage_common.streaming import StreamMessage
from services.parser_worker.parser import new_template_miner
from services.parser_worker.worker import persist_batch


@pytest.fixture
async def sessionmaker() -> Any:
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


def raw_msg(i: int, raw: str) -> StreamMessage:
    return StreamMessage(
        stream="logs.raw",
        msg_id=f"{i}-0".encode(),
        fields={
            "event_id": hashlib.sha256(str(i).encode()).hexdigest(),
            "device_id": "node-1",
            "ts": "2026-01-02T03:04:05.000000Z",
            "raw": raw,
        },
    )


@pytest.mark.unit
async def test_persist_batch_writes_events_and_templates(sessionmaker: Any) -> None:
    sm = sessionmaker
    miner = new_template_miner()
    async with sm() as session, session.begin():
        payloads = await persist_batch(
            session,
            miner,
            [raw_msg(1, "connection refused to 8080"), raw_msg(2, "job ok")],
        )
    assert len(payloads) == 2
    async with sm() as session:
        assert (await session.scalar(select(func.count(Event.event_id)))) == 2
        assert (await session.scalar(select(func.count(Template.id)))) == 2


@pytest.mark.unit
async def test_replayed_batch_is_fully_idempotent(sessionmaker: Any) -> None:
    """Replaying the same messages twice: 2 unique events, counts not doubled,
    and the outbox only got ONE payload per event (no duplicate hand-off)."""
    sm = sessionmaker
    miner = new_template_miner()
    batch = [
        raw_msg(1, "connection refused to 8080"),
        raw_msg(2, "connection refused to 9090"),
    ]
    for _ in range(2):
        async with sm() as session, session.begin():
            payloads = await persist_batch(session, miner, batch)
    assert payloads == []  # second pass inserted nothing new

    async with sm() as session:
        assert (await session.scalar(select(func.count(Event.event_id)))) == 2
        counts = await session.scalars(select(Template.count))
        assert list(counts) == [2]  # one bump per new event, not 4
        outbox = (await session.scalars(select(Outbox))).all()
        assert len(outbox) == 2
        assert all(row.stream == "logs.parsed" for row in outbox)


@pytest.mark.unit
async def test_duplicate_event_id_in_same_batch_counts_once(sessionmaker: Any) -> None:
    sm = sessionmaker
    miner = new_template_miner()
    line = "connection refused to 8080"
    fields = {
        "event_id": "e" * 64,
        "device_id": "node-1",
        "ts": "2026-01-02T03:04:05.000000Z",
        "raw": line,
    }
    dup = StreamMessage(stream="logs.raw", msg_id=b"2-0", fields=dict(fields))
    dup2 = StreamMessage(stream="logs.raw", msg_id=b"3-0", fields=dict(fields))
    async with sm() as session, session.begin():
        payloads = await persist_batch(session, miner, [dup, dup2])
    assert len(payloads) == 1
    async with sm() as session:
        assert (await session.scalar(select(func.count(Event.event_id)))) == 1
        counts = await session.scalars(select(Template.count))
        assert list(counts) == [1]


@pytest.mark.unit
async def test_missing_payload_field_raises_poison(sessionmaker: Any) -> None:
    sm = sessionmaker
    miner = new_template_miner()
    bad = StreamMessage(stream="logs.raw", msg_id=b"1-0", fields={"event_id": "e" * 64})
    with pytest.raises(ValueError, match="missing fields"):
        async with sm() as session, session.begin():
            await persist_batch(session, miner, [bad])


@pytest.mark.unit
async def test_outbox_payloads_carry_parsed_fields(sessionmaker: Any) -> None:
    sm = sessionmaker
    miner = new_template_miner()
    async with sm() as session, session.begin():
        payloads = await persist_batch(
            session, miner, [raw_msg(1, "connection refused to 8080")]
        )
    payload = payloads[0]
    assert payload["event_id"] == hashlib.sha256(b"1").hexdigest()
    assert payload["template_id"]
    assert payload["device_id"] == "node-1"
