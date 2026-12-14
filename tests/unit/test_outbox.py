"""Unit tests for the transactional outbox (durable DB-to-stream hand-off).

Runs against in-memory sqlite: the relay logic (read pending, publish, mark)
is what matters here, and the JSONB column uses a sqlite JSON variant so the
same code paths run without Postgres.
"""

from collections.abc import AsyncIterator

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from logtriage_common.db import Base, Outbox
from logtriage_common.outbox import OutboxRelay, enqueue_outbox


class FakeStreamClient:
    def __init__(self) -> None:
        self.written: dict[str, list[dict[str, str]]] = {}

    async def xadd(self, stream: str, fields: dict[str, str]) -> None:
        # Mirror redis-py: XADD rejects None field values, so a payload the
        # relay passes through with a None value must fail loudly here.
        for key, value in fields.items():
            if value is None:
                raise ValueError(f"XADD rejects None value for field {key!r}")
        self.written.setdefault(stream, []).append(fields)


@pytest.fixture()
async def sessionmaker() -> AsyncIterator[async_sessionmaker]:
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture()
def client() -> FakeStreamClient:
    return FakeStreamClient()


@pytest.mark.unit
async def test_enqueue_and_relay_publish_in_order(
    sessionmaker: async_sessionmaker, client: FakeStreamClient
) -> None:
    async with sessionmaker() as session:
        await enqueue_outbox(
            session,
            "logs.parsed",
            [{"event_id": "a" * 64}, {"event_id": "b" * 64}],
        )
        await session.commit()

    relay = OutboxRelay(sessionmaker, client)
    assert await relay.relay_once() == 2
    assert [p["event_id"] for p in client.written["logs.parsed"]] == [
        "a" * 64,
        "b" * 64,
    ]

    async with sessionmaker() as session:
        pending = await session.scalar(
            select(func.count()).select_from(Outbox).where(Outbox.relayed_at.is_(None))
        )
        assert pending == 0
        rows = (await session.scalars(select(Outbox))).all()
        assert all(r.relayed_at is not None for r in rows)


@pytest.mark.unit
async def test_relay_is_idempotent_no_double_publish(
    sessionmaker: async_sessionmaker, client: FakeStreamClient
) -> None:
    async with sessionmaker() as session:
        await enqueue_outbox(session, "logs.parsed", [{"event_id": "a" * 64}])
        await session.commit()

    relay = OutboxRelay(sessionmaker, client)
    assert await relay.relay_once() == 1
    assert await relay.relay_once() == 0  # nothing pending
    assert len(client.written["logs.parsed"]) == 1


@pytest.mark.unit
async def test_relay_batching_leaves_overflow_pending(
    sessionmaker: async_sessionmaker, client: FakeStreamClient
) -> None:
    async with sessionmaker() as session:
        await enqueue_outbox(session, "logs.parsed", [{"n": str(i)} for i in range(5)])
        await session.commit()

    relay = OutboxRelay(sessionmaker, client)
    assert await relay.relay_once(batch_size=3) == 3
    assert len(client.written["logs.parsed"]) == 3
    assert await relay.relay_once(batch_size=3) == 2
    assert len(client.written["logs.parsed"]) == 5


@pytest.mark.unit
async def test_enqueue_without_commit_publishes_nothing(
    sessionmaker: async_sessionmaker, client: FakeStreamClient
) -> None:
    """Rollback semantics: an uncommitted outbox row must never publish."""
    async with sessionmaker() as session:
        await enqueue_outbox(session, "logs.parsed", [{"event_id": "x"}])
        await session.rollback()

    relay = OutboxRelay(sessionmaker, client)
    assert await relay.relay_once() == 0
    assert "logs.parsed" not in client.written


@pytest.mark.unit
async def test_relay_coerces_none_payload_fields(
    sessionmaker: async_sessionmaker, client: FakeStreamClient
) -> None:
    """A payload field the worker left unset (trace_context=None) must reach
    the stream as an empty string: redis-py XADD rejects None values, so the
    relay normalises them instead of failing the whole batch."""
    async with sessionmaker() as session:
        await enqueue_outbox(
            session,
            "logs.parsed",
            [{"event_id": "a" * 64, "trace_context": None}],
        )
        await session.commit()

    relay = OutboxRelay(sessionmaker, client)
    assert await relay.relay_once() == 1
    assert client.written["logs.parsed"] == [
        {"event_id": "a" * 64, "trace_context": ""}
    ]


@pytest.mark.unit
async def test_publish_before_mark_replay_window_is_safe_by_design(
    sessionmaker: async_sessionmaker, client: FakeStreamClient
) -> None:
    """Crash after XADD, before mark: relay re-publishes on the next pass.

    That is the at-least-once contract; the downstream consumer dedupes on
    event_id. This test documents the window rather than hiding it.
    """
    async with sessionmaker() as session:
        await enqueue_outbox(session, "logs.parsed", [{"event_id": "dup"}])
        await session.commit()

    class CrashBeforeMark(FakeStreamClient):
        """Fails only on the first XADD, as a one-off crash would."""

        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        async def xadd(self, stream: str, fields: dict[str, str]) -> None:
            self.calls += 1
            await super().xadd(stream, fields)
            if self.calls == 1:
                raise RuntimeError("crash before mark")

    crashy = CrashBeforeMark()
    relay = OutboxRelay(sessionmaker, crashy)
    with pytest.raises(RuntimeError):
        await relay.relay_once()
    # Row still pending -> republished on retry, exactly the replay window.
    assert await relay.relay_once() == 1
    assert len(crashy.written["logs.parsed"]) == 2  # replayed, not lost
