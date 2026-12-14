"""Shutdown-aware worker runner shared by all stream workers.

One place owns the loop shape every worker needs:

- read up to batch_size messages (XREADGROUP, block timeout keeps shutdown
  responsive);
- hand the batch to a handler that owns its own Postgres transaction and
  returns only after commit, then ack (ack-after-commit);
- between batches and again at shutdown, drain the transactional outbox to
  Redis (the durable DB-to-stream hand-off, ADR 0002);
- on stop signal: finish the in-flight batch, ack it, drain the outbox until
  empty (bounded), then exit. No batch is abandoned mid-transaction;
- recover messages stuck in a dead peer's pending list with a periodic
  XAUTOCLAIM pass so a killed worker's work is redone, not lost (at-least-
  once; consumers dedupe on event_id).

Failure handling stays in StreamConsumer (retries via pending/claims, DLQ
after max attempts, poison routing). The runner only adds backoff between
consecutive failed batches so a down Postgres does not spin the CPU.
"""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from logtriage_common.outbox import RELAY_BATCH_SIZE, OutboxRelay
from logtriage_common.streaming import (
    StreamConsumer,
    StreamMessage,
    backoff_delay,
)

log = structlog.get_logger()

# How many relay passes shutdown may spend draining a large backlog before
# giving up (each pass publishes up to RELAY_BATCH_SIZE rows).
MAX_SHUTDOWN_RELAY_PASSES = 200

# Run a stale-claim pass roughly every N loop iterations (read_batch blocks
# for block_ms, so this is a soft cadence, not a timer).
CLAIM_EVERY_N_LOOPS = 60

Handler = Callable[[list[StreamMessage]], Awaitable[None]]


async def _drain_outbox(relay: OutboxRelay) -> int:
    """Publish every pending outbox row; returns the total relayed count."""
    total = 0
    while True:
        count = await relay.relay_once(RELAY_BATCH_SIZE)
        total += count
        if count < RELAY_BATCH_SIZE:
            return total


async def run_worker_loop(
    consumer: StreamConsumer,
    stream: str,
    handle_batch: Handler,
    sessionmaker: async_sessionmaker[AsyncSession],
    client: Any,
    stop: asyncio.Event,
    consumer_name: str = "worker",
) -> int:
    """Consume ``stream`` until ``stop`` is set, then drain and return.

    ``handle_batch`` must run its own Postgres transaction and raise on
    failure (the consumer decides retry vs DLQ). Returns the number of
    successfully processed batches, mostly for tests and metrics.
    """
    relay = OutboxRelay(sessionmaker, client)
    # The group must exist before the first XREADGROUP/XAUTOCLAIM: real Redis
    # answers NOGROUP otherwise (in-memory fakes hide this in unit tests).
    await consumer.ensure_group(stream)
    consecutive_failures = 0
    loops = 0
    processed = 0

    while not stop.is_set():
        if consecutive_failures:
            await asyncio.sleep(backoff_delay(min(consecutive_failures, 5)))

        # Take over work abandoned by a crashed peer so it is redone.
        if loops and loops % CLAIM_EVERY_N_LOOPS == 0:
            stale = await consumer.claim_stale(stream)
            if stale:
                log.info("claimed_stale", consumer=consumer_name, count=len(stale))
                await consumer.process(stream, handle_batch, stale)
                await _drain_outbox(relay)

        batch = await consumer.read_batch(stream)
        loops += 1
        if not batch:
            consecutive_failures = 0
            await relay.relay_once(RELAY_BATCH_SIZE)
            continue
        try:
            await consumer.process(stream, handle_batch, batch)
            consecutive_failures = 0
            processed += 1
        except Exception as exc:  # noqa: BLE001 - consumer already logged it
            consecutive_failures += 1
            log.warning(
                "worker_loop_batch_failed",
                consumer=consumer_name,
                error=str(exc)[:200],
                consecutive_failures=consecutive_failures,
            )
        # Publish downstream messages promptly instead of waiting for idle.
        await _drain_outbox(relay)

    # Graceful shutdown: the in-flight batch already finished (process is not
    # interrupted mid-handler by the stop event); drain the outbox so nothing
    # committed to Postgres fails to reach the next stream.
    relayed = await _drain_outbox_bounded(relay)
    log.info(
        "worker_stopped",
        consumer=consumer_name,
        processed_batches=processed,
        relayed_on_shutdown=relayed,
    )
    return processed


async def _drain_outbox_bounded(relay: OutboxRelay) -> int:
    """Drain the outbox at shutdown with a pass cap so a permanently failing
    Redis cannot hang the process forever."""
    total = 0
    for _ in range(MAX_SHUTDOWN_RELAY_PASSES):
        try:
            count = await relay.relay_once(RELAY_BATCH_SIZE)
        except Exception as exc:  # noqa: BLE001 - shutdown must not crash
            log.warning("shutdown_relay_failed", error=str(exc)[:200])
            return total
        total += count
        if count < RELAY_BATCH_SIZE:
            return total
    return total
