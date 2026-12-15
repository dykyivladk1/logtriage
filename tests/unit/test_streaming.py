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
    SOURCE_FIELD,
    ConsumerConfig,
    PoisonMessage,
    StreamConsumer,
    StreamMessage,
    backoff_delay,
    redrive,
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

    async def xrange(
        self, key: str, min: str = "-", max: str = "+", count: int = 100
    ) -> list[tuple[bytes, dict[bytes, bytes]]]:
        return list(self.streams.get(key, []))[:count]

    async def xdel(self, key: str, *ids: bytes) -> int:
        entries = self.streams.get(key, [])
        before = len(entries)
        self.streams[key] = [e for e in entries if e[0] not in ids]
        return before - len(self.streams[key])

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


class BytesReplyRedis(FakeRedis):
    """FakeRedis variant that mimics redis-py without decode_responses:
    stream names in XREADGROUP replies come back as bytes (the CI integration
    tests caught a shape-detection bug that str-keyed fakes hid)."""

    async def xreadgroup(  # type: ignore[override]
        self,
        group: str,
        consumer: str,
        streams: dict[str, str],
        count: int = 10,
        block: int = 0,
    ) -> list[tuple[bytes, list[tuple[bytes, dict[bytes, bytes]]]]]:
        out = await super().xreadgroup(group, consumer, streams, count, block)
        return [(key.encode(), batch) for key, batch in out]

    async def xautoclaim(  # type: ignore[override]
        self,
        key: str,
        group: str,
        consumer: str,
        min_idle_time: int,
        start_id: bytes = b"0-0",
        count: int = 10,
    ) -> tuple[bytes, list[tuple[bytes, dict[bytes, bytes]]], list[bytes]]:
        # Real replies are already bytes here; unchanged shape.
        return await super().xautoclaim(
            key, group, consumer, min_idle_time, start_id, count
        )


@pytest.mark.unit
async def test_decode_handles_bytes_stream_names_like_real_redis() -> None:
    """XREADGROUP replies with bytes stream names (real redis-py) must decode
    as nested batches, not be mistaken for flat XAUTOCLAIM pairs."""
    client = BytesReplyRedis()
    await client.xadd("logs.raw", {"event_id": "b1", "raw": "line one"})
    await client.xadd("logs.raw", {"event_id": "b2", "raw": "line two"})
    consumer = make_consumer(client)
    await consumer.ensure_group("logs.raw")

    processed: list[StreamMessage] = []

    async def handler(batch: list[StreamMessage]) -> None:
        processed.extend(batch)

    await consumer.process("logs.raw", handler)
    assert [m.fields["event_id"] for m in processed] == ["b1", "b2"]
    assert processed[0].stream == "logs.raw"
    assert client.pending_count("logs.raw") == 0  # acked normally


class NilReplyRedis(FakeRedis):
    """FakeRedis variant whose blocking XREADGROUP times out: real redis-py
    returns a nil reply (None) in that case, not an empty list."""

    def __init__(self) -> None:
        self.nil_replies_left = 1
        super().__init__()

    async def xreadgroup(  # type: ignore[override]
        self,
        group: str,
        consumer: str,
        streams: dict[str, str],
        count: int = 10,
        block: int = 0,
    ) -> Any:
        if self.nil_replies_left > 0:
            self.nil_replies_left -= 1
            return None  # nil reply from a timed-out blocking read
        return await super().xreadgroup(group, consumer, streams, count, block)


@pytest.mark.unit
async def test_read_batch_tolerates_nil_reply_from_blocking_read() -> None:
    """A timed-out blocking XREADGROUP returns None (nil reply) in real
    redis-py; read_batch must treat it as "no messages", not crash iterating
    it. Regression for a class of bug only the real-service CI step can hit."""
    client = NilReplyRedis()
    await client.xadd("logs.raw", {"event_id": "n1"})
    consumer = make_consumer(client)
    await consumer.ensure_group("logs.raw")

    processed: list[StreamMessage] = []

    async def handler(batch: list[StreamMessage]) -> None:
        processed.extend(batch)

    # First read times out (nil), the next returns the message normally.
    await consumer.process("logs.raw", handler)
    await consumer.process("logs.raw", handler)
    assert [m.fields["event_id"] for m in processed] == ["n1"]
    assert client.pending_count("logs.raw") == 0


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


# -- step 17: poison messages, backoff, redrive ----------------------------


@pytest.mark.unit
async def test_poison_message_goes_straight_to_dlq_never_retried() -> None:
    """A handler-raised PoisonMessage dead-letters immediately and is acked,
    with the source stream recorded for redrive. No retry loop, no pending."""
    client = FakeRedis()
    for i in range(3):
        await client.xadd("logs.raw", {"event_id": f"e{i}", "raw": "bad"})
    consumer = make_consumer(client, max_attempts=5)
    await consumer.ensure_group("logs.raw")

    async def validator(batch: list[StreamMessage]) -> None:
        raise PoisonMessage("malformed line")

    await consumer.process("logs.raw", validator)

    assert client.pending_count("logs.raw") == 0  # acked, not pending
    assert client.dlq_size() == 3
    dead = client.streams["logs.dlq"]
    assert all(d[1][SOURCE_FIELD.encode()] == b"logs.raw" for d in dead)
    assert all(d[1][ATTEMPTS_FIELD.encode()] == b"poison" for d in dead)
    assert b"malformed line" in dead[0][1][ERROR_FIELD.encode()]
    assert dead[0][1][b"event_id"] == b"e0"  # original payload intact

    # No retry: claiming the (empty) pending list yields nothing.
    assert await consumer.claim_stale("logs.raw") == []


@pytest.mark.unit
async def test_redrive_republishes_to_source_and_clears_dlq() -> None:
    client = FakeRedis()
    await client.xadd("logs.raw", {"event_id": "a", "raw": "line"})
    consumer = make_consumer(client, max_attempts=2)
    await consumer.ensure_group("logs.raw")

    async def failing(batch: list[StreamMessage]) -> None:
        raise RuntimeError("transient")

    # Exhaust attempts -> DLQ with provenance.
    await consumer.process("logs.raw", failing)
    claimed = await consumer.claim_stale("logs.raw")
    await consumer.process("logs.raw", failing, messages=claimed)
    assert client.dlq_size() == 1
    assert client.pending_count("logs.raw") == 0

    # Redrive: entry returns to logs.raw without bookkeeping fields, DLQ empty.
    assert await redrive(client, "logs.dlq") == 1
    assert client.dlq_size() == 0
    redelivered = client.streams["logs.raw"][1:]
    assert len(redelivered) == 1
    fields = {k.decode(): v.decode() for k, v in redelivered[0][1].items()}
    assert fields["event_id"] == "a"
    assert SOURCE_FIELD not in fields
    assert ATTEMPTS_FIELD not in fields
    assert ERROR_FIELD not in fields

    # The redriven message is processable again by a healthy consumer.
    batch = await consumer.read_batch("logs.raw")
    assert len(batch) == 1


@pytest.mark.unit
async def test_redrive_skips_entries_without_source_provenance() -> None:
    """A foreign DLQ entry with no _source_stream is never deleted blindly."""
    client = FakeRedis()
    await client.xadd("logs.dlq", {"event_id": "orphan"})
    assert await redrive(client, "logs.dlq") == 0
    assert client.dlq_size() == 1


@pytest.mark.unit
async def test_redrive_empty_dlq_returns_zero() -> None:
    client = FakeRedis()
    assert await redrive(client, "logs.dlq") == 0


@pytest.mark.unit
async def test_redrive_honours_batch_size() -> None:
    client = FakeRedis()
    for i in range(5):
        await client.xadd("logs.dlq", {SOURCE_FIELD: "logs.raw", "event_id": f"e{i}"})
    assert await redrive(client, "logs.dlq", batch_size=3) == 3
    assert client.dlq_size() == 2
    assert await redrive(client, "logs.dlq", batch_size=3) == 2
    assert client.dlq_size() == 0
    assert len(client.streams["logs.raw"]) == 5


class UniformRng:
    """Deterministic stand-in for random.Random in backoff tests.

    Mimics random.uniform(a, b) = a + (b - a) * fraction.
    """

    def __init__(self, fraction: float) -> None:
        self.fraction = fraction

    def uniform(self, a: float, b: float) -> float:
        return a + (b - a) * self.fraction


@pytest.mark.unit
def test_backoff_delay_exponential_growth_with_cap() -> None:
    zero_jitter = {"jitter": 0.0}
    assert backoff_delay(1, rng=UniformRng(0.0), **zero_jitter) == pytest.approx(0.5)
    assert backoff_delay(2, rng=UniformRng(0.0), **zero_jitter) == pytest.approx(1.0)
    assert backoff_delay(3, rng=UniformRng(0.0), **zero_jitter) == pytest.approx(2.0)
    assert backoff_delay(10, rng=UniformRng(0.0), **zero_jitter) == pytest.approx(
        30.0
    )  # capped
    assert backoff_delay(100, rng=UniformRng(0.0), **zero_jitter) == pytest.approx(
        30.0
    )  # capped again


@pytest.mark.unit
def test_backoff_delay_jitter_stays_within_bounds() -> None:
    delay = backoff_delay(1, jitter=0.2, rng=UniformRng(0.1))
    assert 0.4 <= delay <= 0.6
    # jitter=0 means no spread; any rng value is irrelevant.
    assert backoff_delay(1, jitter=0.0, rng=UniformRng(1e9)) == pytest.approx(0.5)
    assert backoff_delay(1, jitter=0.0, rng=UniformRng(-1e9)) == pytest.approx(0.5)


@pytest.mark.unit
def test_backoff_delay_never_negative() -> None:
    # A large negative roll must not produce a negative delay.
    assert backoff_delay(1, jitter=10.0, rng=UniformRng(-1e9)) == 0.0
