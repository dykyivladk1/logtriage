"""Transactional outbox: durable DB-to-stream hand-off helpers.

A worker that both writes Postgres and publishes downstream to a Redis
stream writes its payload into the ``outbox`` table inside the same
transaction as its results. A separate relay (or the same worker between
batches) reads pending rows in primary-key order, XADDs them, then marks
them relayed. Crash windows:

- crash before commit: nothing happened, no row, no message;
- crash after commit, before relay: the row is still pending and the relay
  publishes it (at-least-once);
- crash after XADD, before mark: the relay republishes on the next pass.
  Downstream consumers dedupe on event_id, so a replayed message is
  idempotent, never double-counted.

This is the durable hand-off the at-least-once design requires; ack-after-
commit alone cannot cover the DB-to-stream boundary.
"""

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from logtriage_common.db import Outbox

RELAY_BATCH_SIZE = 100


async def enqueue_outbox(
    session: AsyncSession, stream: str, payloads: list[dict[str, Any]]
) -> None:
    """Insert outbox rows inside the caller's transaction."""
    session.add_all(Outbox(stream=stream, payload=payload) for payload in payloads)


class OutboxRelay:
    """Publishes pending outbox rows to their streams, then marks them."""

    def __init__(
        self, sessionmaker: async_sessionmaker[AsyncSession], client: Any
    ) -> None:
        self._sessionmaker = sessionmaker
        self._client = client

    async def relay_once(self, batch_size: int = RELAY_BATCH_SIZE) -> int:
        """One relay pass. Returns the number of rows published.

        Rows are claimed in id order without a lease; a concurrent relay
        would republish a batch, which is safe (idempotent consumers) but
        wasteful, so run one relay per deployment.
        """
        async with self._sessionmaker() as session:
            rows = (
                await session.scalars(
                    select(Outbox)
                    .where(Outbox.relayed_at.is_(None))
                    .order_by(Outbox.id)
                    .limit(batch_size)
                )
            ).all()
            if not rows:
                return 0

            # Publish first, mark second: a crash between the two replays the
            # row (idempotent downstream), the reverse would lose it.
            # XADD rejects None values, so a payload field the upstream worker
            # left unset (e.g. trace_context) serialises as an empty string.
            for row in rows:
                payload = {
                    str(k): "" if v is None else v for k, v in dict(row.payload).items()
                }
                await self._client.xadd(row.stream, payload)
            await session.execute(
                update(Outbox)
                .where(Outbox.id.in_([row.id for row in rows]))
                .values(relayed_at=datetime.now(UTC))
            )
            await session.commit()
            return len(rows)

    async def run(self, poll_seconds: float = 0.5) -> AsyncIterator[int]:
        """Simple poll loop generator; workers call this inside their own
        shutdown-aware runner. Yields counts per pass so tests and metrics
        can observe progress without sleeping in the generator.
        """
        import asyncio

        while True:
            count = await self.relay_once()
            yield count
            if count == 0:
                await asyncio.sleep(poll_seconds)
