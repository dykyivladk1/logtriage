"""Unit tests for the stream consumer abstraction.

A fake Redis implements the stream commands the consumer uses: reads, acks,
claims, DLQ writes. No network. The tests pin down the boundaries the
reliability story depends on: ack only after the handler succeeds, failures
stay pending, dead letters carry the error and attempt count, and claimed
stale messages are reprocessable.
"""

from typing import Any

import pytest

from logtriage_common.streaming import (
    ATTEMPTS_FIELD,
    ERROR_FIELD,
    ConsumerConfig,
    StreamConsumer,
    StreamMessage,
)


class FakeRedis:
    """In-memory double for the stream commands StreamConsumer uses."""

    def __init__(self) -> None:
        self.streams: dict[str, list[tuple[bytes, dict[bytes, bytes]]]] = {}
        self.pending: dict[str, list[bytes]] = {}
        self.groups: set[tuple[str, str]] = set()
        self.entries_read = 0
        self.fail_readgroup = False

    # -- producer side -------------------------------------------------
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
    ) -> Any:
        if (key, group) in self.groups:
            raise ValueError(f"BUSYGROUP Consumer Group {group} already exists")
        self.groups.add((key, group))
        self.pending.setdefault(key, [])
        return None

    # -- consumer side -------------------------------------------------
    async def xreadgroup(
        self,
        group: str,
        consumer: str,
        streams: dict[str, str],
        count: int = 10,
        block: int = 0,
    ) -> list[tuple[str, list[tuple[bytes, dict[bytes, bytes]]]]]:
        if self.fail_readgroup:
            raise ConnectionError("redis down")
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

    # -- introspection -------------------------------------------------
    def dlq_size(self) -> int:
        return len(self.streams.get("logs.dlq", []))

    def pending_count(self, key: str) -> int:
        return len(self.pending.get(key, []))


def make_consumer(client: FakeRedis, **overrides: Any) -> StreamConsumer:
    cfg = ConsumerConfig(group="workers", consumer="c1", **overrides)
    return StreamConsumer(client, cfg)


def msg(i: int = 0, event_id: str = "e" * 64) -> StreamMessage:
    return StreamMessage(
        stream="logs.raw", msg_id=f"{i + 1}-0".encode(), fields={"event_id": event_id}
    )


@pytest.mark.unit
async def test_ensure_group_idempotent() -> None:
    client = FakeRedis()
    consumer = make_consumer(client)
    await consumer.ensure_group("logs.raw")
    await consumer.ensure_group("logs.raw")  # BUSYGROUP swallowed
    assert ("logs.raw", "workers") in client.groups


@pytest.mark.unit
async def test_process_acks_only_after_handler_succeeds() -> None:
    """The handler commits its own work; ack happens strictly after it returns."""
    client = FakeRedis()
    await client.xadd("logs.raw", {"event_id": "a"})
    consumer = make_consumer(client)
    await consumer.ensure_group("logs.raw")

    calls: list[list[StreamMessage]] = []

    async def handler(batch: list[StreamMessage]) -> None:
        assert client.pending_count("logs.raw") == 1  # still pending inside handler
        calls.append(batch)

    await consumer.process("logs.raw", handler)
    assert len(calls) == 1
    assert calls[0][0].fields["event_id"] == "a"
    assert client.pending_count("logs.raw") == 0  # acked after commit


@pytest.mark.unit
async def test_failed_batch_stays_pending_and_retries_via_claim() -> None:
    """`>` hands a message out once; retries happen when the message is
    re-claimed after the idle threshold, exactly like a crashed worker's
    pending entries would be.
    """
    client = FakeRedis()
    await client.xadd("logs.raw", {"event_id": "a"})
    consumer = make_consumer(client, max_attempts=5)
    await consumer.ensure_group("logs.raw")

    async def failing(batch: list[StreamMessage]) -> None:
        raise RuntimeError("db down")

    await consumer.process("logs.raw", failing)
    assert client.pending_count("logs.raw") == 1
    assert client.dlq_size() == 0

    for _ in range(3):
        claimed = await consumer.claim_stale("logs.raw")
        assert len(claimed) == 1
        await consumer.process("logs.raw", failing, messages=claimed)
    assert client.pending_count("logs.raw") == 1
    assert client.dlq_size() == 0

    # 5th failure hits max_attempts -> DLQ + ack
    claimed = await consumer.claim_stale("logs.raw")
    await consumer.process("logs.raw", failing, messages=claimed)
    assert client.dlq_size() == 1
    assert client.pending_count("logs.raw") == 0
    dead = client.streams["logs.dlq"][0][1]
    assert dead[ATTEMPTS_FIELD.encode()] == b"5"
    assert b"db down" in dead[ERROR_FIELD.encode()]
    assert dead[b"event_id"] == b"a"  # original payload preserved


@pytest.mark.unit
async def test_handler_success_after_failures_acks_and_resets() -> None:
    client = FakeRedis()
    await client.xadd("logs.raw", {"event_id": "a"})
    consumer = make_consumer(client, max_attempts=3)
    await consumer.ensure_group("logs.raw")

    async def failing(batch: list[StreamMessage]) -> None:
        raise RuntimeError("boom")

    async def ok(batch: list[StreamMessage]) -> None:
        return None

    await consumer.process("logs.raw", failing)
    claimed = await consumer.claim_stale("logs.raw")
    await consumer.process("logs.raw", failing, messages=claimed)
    claimed = await consumer.claim_stale("logs.raw")
    await consumer.process("logs.raw", ok, messages=claimed)  # before max_attempts
    assert client.pending_count("logs.raw") == 0
    assert client.dlq_size() == 0


@pytest.mark.unit
async def test_claim_stale_returns_pending_messages() -> None:
    client = FakeRedis()
    await client.xadd("logs.raw", {"event_id": "stale"})
    consumer = make_consumer(client, claim_idle_ms=60_000)
    await consumer.ensure_group("logs.raw")

    # First deliver the message to a consumer (it lands in the PEL), then
    # claim it back as a recovery pass would.
    async def crash(batch: list[StreamMessage]) -> None:
        raise RuntimeError("worker died mid-batch")

    await consumer.process("logs.raw", crash)
    assert client.pending_count("logs.raw") == 1

    claimed = await consumer.claim_stale("logs.raw")
    assert len(claimed) == 1
    assert claimed[0].fields["event_id"] == "stale"

    async def ok(batch: list[StreamMessage]) -> None:
        return None

    await consumer.process("logs.raw", ok, messages=claimed)
    assert client.pending_count("logs.raw") == 0


@pytest.mark.unit
async def test_read_batch_empty_returns_no_messages() -> None:
    client = FakeRedis()
    consumer = make_consumer(client)
    await consumer.ensure_group("logs.raw")
    processed: list[StreamMessage] = []

    async def handler(batch: list[StreamMessage]) -> None:
        processed.extend(batch)

    await consumer.process("logs.raw", handler)
    assert processed == []


@pytest.mark.unit
async def test_read_failure_propagates_so_caller_backs_off() -> None:
    client = FakeRedis()
    client.fail_readgroup = True
    consumer = make_consumer(client)
    await consumer.ensure_group("logs.raw")

    async def handler(batch: list[StreamMessage]) -> None:
        return None

    with pytest.raises(ConnectionError):
        await consumer.process("logs.raw", handler)
