"""Redis Streams producer for ingest-api.

Publishing is per-line XADD into `logs.raw`. Idempotency does not live here:
the event_id in the payload is the dedup key the parser-worker enforces with
INSERT ... ON CONFLICT DO NOTHING (at-least-once delivery, ADR 2).
"""

import redis.asyncio as redis

from logtriage_common.schemas import StreamEvent

RAW_STREAM = "logs.raw"


class RawStreamPublisher:
    """Thin wrapper so tests and later consumers share one enqueue path."""

    def __init__(self, client: redis.Redis) -> None:
        self._client = client

    async def stream_length(self) -> int:
        return int(await self._client.xlen(RAW_STREAM))

    async def publish(self, events: list[StreamEvent]) -> int:
        """Add events to logs.raw; returns the number of entries written."""
        if not events:
            return 0
        pipeline = self._client.pipeline(transaction=False)
        for event in events:
            payload = event.model_dump(mode="json")
            # redis-py's stream field type is a broad union; cast keeps mypy
            # strict happy without changing runtime behavior.
            redis_payload: dict[
                bytes | bytearray | memoryview[int] | str | int | float,
                bytes | bytearray | memoryview[int] | str | int | float,
            ] = payload  # type: ignore[assignment]
            pipeline.xadd(RAW_STREAM, redis_payload)
        await pipeline.execute()
        return len(events)
