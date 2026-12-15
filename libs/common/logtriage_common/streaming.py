"""Redis Streams consumer abstraction shared by all workers.

Responsibilities of :class:`StreamConsumer`:

- ensure a consumer group exists (XGROUP CREATE, MKSTREAM, ignore BUSYGROUP);
- read a batch with XREADGROUP (up to ``batch_size`` messages, with a block
  timeout so graceful shutdown stays responsive);
- hand each batch to a caller-provided handler that must commit its own work
  (Postgres transaction) *before* returning; only then are messages acked
  (XACK). This is the "ack after commit" boundary from the spec;
- recover messages stuck in a peer's pending list with XAUTOCLAIM after
  ``claim_idle_ms``; claimed messages are reprocessed (at-least-once) and
  consumers dedupe on event_id;
- move permanently failing messages to the dead-letter stream with the
  original payload, the error and the attempt count.

The class takes the async redis client as a plain argument (no network in
unit tests; fakes implement the same methods).
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import structlog

log = structlog.get_logger()

# Field names every stream payload uses.
EVENT_ID_FIELD = "event_id"

# Retry/dead-letter bookkeeping fields added on top of the original payload.
ATTEMPTS_FIELD = "_attempts"
ERROR_FIELD = "_error"
SOURCE_FIELD = "_source_stream"


class PoisonMessage(Exception):
    """A message that fails validation and must never be retried.

    Raising this from a handler sends the message straight to the DLQ
    (spec: "a message that fails validation goes straight to the DLQ,
    never into a retry loop").
    """


def backoff_delay(
    attempt: int,
    base_seconds: float = 0.5,
    cap_seconds: float = 30.0,
    jitter: float = 0.2,
    rng: Any = None,
) -> float:
    """Exponential backoff with additive jitter for retry loops.

    ``attempt`` starts at 1. Delay = min(base * 2^(attempt-1), cap), plus a
    uniform +/-jitter fraction so concurrent workers do not retry in lockstep.
    ``rng`` is injectable for deterministic tests (needs a ``uniform(a, b)``).
    """
    import random as _random

    exponent = min(attempt - 1, 60)  # guard against overflow on absurd inputs
    delay = min(base_seconds * (2**exponent), cap_seconds)
    spread = delay * jitter
    roller = rng if rng is not None else _random
    roll = float(roller.uniform(-spread, spread))
    result: float = max(0.0, delay + roll)
    return result


@dataclass
class StreamMessage:
    """One decoded stream entry."""

    stream: str
    msg_id: bytes
    fields: dict[str, str]
    attempts: int = 0

    def get(self, key: str) -> str | None:
        return self.fields.get(key)


Handler = Callable[[list[StreamMessage]], Awaitable[None]]


@dataclass
class ConsumerConfig:
    group: str
    consumer: str
    batch_size: int = 100
    block_ms: int = 1_000
    claim_idle_ms: int = 60_000
    max_attempts: int = 5
    dlq_stream: str = "logs.dlq"


class StreamConsumer:
    """Consumer-group reader with ack-after-commit, claims and DLQ routing."""

    def __init__(self, client: Any, config: ConsumerConfig) -> None:
        self._client = client
        self._config = config
        # In-memory attempt counters keyed by stream message id. Attempts of
        # messages owned by other consumers are unknown here; their counters
        # restart when claimed, which keeps this bounded rather than
        # pretending cross-process precision we do not have.
        self._attempts: dict[bytes, int] = {}

    async def ensure_group(self, stream: str) -> None:
        """Create the group idempotently; BUSYGROUP means it already exists."""
        try:
            await self._client.xgroup_create(
                stream, self._config.group, id="0", mkstream=True
            )
        except Exception as exc:  # noqa: BLE001 - redis-py error text carries code
            if "BUSYGROUP" not in str(exc):
                raise

    async def read_batch(self, stream: str) -> list[StreamMessage]:
        """Read up to batch_size new messages, returning decoded entries.

        A blocking XREADGROUP that times out can come back as a nil reply
        (None in redis-py) instead of an empty list, so treat any falsy
        result as "no messages" rather than iterating it.
        """
        result = await self._client.xreadgroup(
            self._config.group,
            self._config.consumer,
            {stream: ">"},
            count=self._config.batch_size,
            block=self._config.block_ms,
        )
        if not result:
            return []
        return _decode(stream, result)

    async def claim_stale(self, stream: str) -> list[StreamMessage]:
        """Take over messages idle longer than the configured threshold.

        One pass per call; the caller loops. min-idle-time keeps this from
        stealing work a live consumer is actively processing.
        """
        result = await self._client.xautoclaim(
            stream,
            self._config.group,
            self._config.consumer,
            min_idle_time=self._config.claim_idle_ms,
            start_id=b"0-0",
            count=self._config.batch_size,
        )
        _next_cursor, raw_messages, _deleted = _unpack_claim(result)
        return _decode(stream, raw_messages)

    async def process(
        self,
        stream: str,
        handler: Handler,
        messages: list[StreamMessage] | None = None,
    ) -> None:
        """Run handler over a batch, then ack. Failures stay pending and are
        retried via claims; after max_attempts the message goes to the DLQ
        and is acked so it cannot block the group. A handler that raises
        PoisonMessage dead-letters the whole batch immediately (poison
        messages never enter the retry loop).
        """
        if messages is None:
            messages = await self.read_batch(stream)
        if not messages:
            return
        try:
            await handler(messages)
        except PoisonMessage as exc:
            await self._dead_letter(stream, messages, exc, attempts="poison")
            return
        except Exception as exc:
            await self._handle_failure(stream, messages, exc)
            return
        await self.ack(stream, messages)

    async def ack(self, stream: str, messages: list[StreamMessage]) -> None:
        ids = [m.msg_id for m in messages]
        if ids:
            await self._client.xack(stream, self._config.group, *ids)

    async def _handle_failure(
        self, stream: str, messages: list[StreamMessage], exc: Exception
    ) -> None:
        """Failed batches are never acked: they stay in the group's pending
        list and are retried when XAUTOCLAIM takes them over after the idle
        threshold. A message that reaches max_attempts goes to the DLQ with
        the error and attempt count, then is acked.
        """
        cfg = self._config
        for msg in messages:
            self._attempts[msg.msg_id] = self._attempts.get(msg.msg_id, 0) + 1

        dead = [m for m in messages if self._attempts[m.msg_id] >= cfg.max_attempts]
        for msg in dead:
            await self._dead_letter(
                stream, [msg], exc, attempts=str(self._attempts.pop(msg.msg_id))
            )
        log.warning(
            "batch_failed",
            stream=stream,
            failed=len(messages),
            dead_lettered=len(dead),
            error=str(exc)[:200],
        )

    async def _dead_letter(
        self,
        stream: str,
        messages: list[StreamMessage],
        exc: Exception,
        attempts: str,
    ) -> None:
        """Write messages to the DLQ with provenance (source stream, error,
        attempt count) and ack them so they cannot block the group."""
        for msg in messages:
            payload = dict(msg.fields)
            payload[SOURCE_FIELD] = stream
            payload[ATTEMPTS_FIELD] = attempts
            payload[ERROR_FIELD] = str(exc)[:1_000]
            await self._client.xadd(self._config.dlq_stream, payload)
            self._attempts.pop(msg.msg_id, None)
        await self.ack(stream, messages)
        log.warning(
            "dead_lettered", stream=stream, count=len(messages), error=str(exc)[:200]
        )


async def redrive(client: Any, dlq_stream: str, batch_size: int = 100) -> int:
    """Move dead-letter messages back to their source stream.

    Reads the whole DLQ with XRANGE, re-publishes each entry to its recorded
    ``_source_stream`` (bookkeeping fields stripped, original payload intact),
    then deletes it from the DLQ with XDEL. Returns the number of messages
    redriven. If re-publishing raises partway through, already-published
    entries are deleted first (they are on their source stream, so nothing
    is lost) and the error propagates so the caller can retry the rest.
    """
    entries = await client.xrange(dlq_stream, min="-", max="+", count=batch_size)
    redriven = 0
    for msg_id, fields in entries:
        decoded = {
            (k.decode() if isinstance(k, bytes) else k): (
                v.decode() if isinstance(v, bytes) else v
            )
            for k, v in (fields or {}).items()
        }
        source = decoded.pop(SOURCE_FIELD, None)
        if not source:
            # No provenance (foreign entry): leave it; deleting someone
            # else's message would be unsafe.
            continue
        for key in (ATTEMPTS_FIELD, ERROR_FIELD):
            decoded.pop(key, None)
        await client.xadd(source, decoded)
        await client.xdel(dlq_stream, msg_id)
        redriven += 1
    return redriven


def _unpack_claim(result: Any) -> tuple[bytes, list[Any], list[Any]]:
    """redis-py returns (next_id, messages, deleted_ids) for XAUTOCLAIM."""
    if isinstance(result, (list, tuple)) and len(result) >= 2:
        return result[0], result[1], result[2] if len(result) > 2 else []
    return b"0-0", [], []


def _decode(
    source: str,
    entries: list[tuple[Any, Any]] | list[tuple[str | bytes, list[tuple[Any, Any]]]],
) -> list[StreamMessage]:
    """Decode XREADGROUP output ((stream, [(id, fields)...]), ...) or a plain
    list of (id, fields) pairs as returned by XAUTOCLAIM.

    redis-py without ``decode_responses`` returns stream names as bytes while
    XAUTOCLAIM ids are bytes too, so the two shapes cannot be told apart by
    id type. Discriminate on structure instead: XREADGROUP entries are
    (stream, list-of-pairs); XAUTOCLAIM entries are (id, mapping).
    """
    messages: list[StreamMessage] = []
    for entry in entries:
        if len(entry) != 2:
            continue  # not a (key, payload) pair at all; nothing to decode
        head, payload = entry
        # Nested form: payload is a list of (id, fields) pairs. The flat form
        # carries a dict/list of fields, never a list of pairs.
        if (
            isinstance(payload, list)
            and payload
            and isinstance(payload[0], (list, tuple))
        ):
            for msg_id, fields in payload:
                messages.append(_decode_entry(_as_str(head), msg_id, fields))
            continue
        messages.append(_decode_entry(source, head, payload))
    return messages


def _decode_entry(stream: str, msg_id: Any, fields: Any) -> StreamMessage:
    decoded = {
        (k.decode() if isinstance(k, bytes) else k): (
            v.decode() if isinstance(v, bytes) else v
        )
        for k, v in (fields or {}).items()
    }
    attempts = int(decoded.pop(ATTEMPTS_FIELD, "0"))
    return StreamMessage(
        stream=stream,
        msg_id=msg_id if isinstance(msg_id, bytes) else str(msg_id).encode(),
        fields=decoded,
        attempts=attempts,
    )


def _as_str(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)
