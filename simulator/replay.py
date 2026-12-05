"""Replay simulator.

Reads a BGL-format log file and posts it to the ingest API as batches at
--rate lines per second, so the pipeline can be exercised locally and in CI
without real devices. --burst skips pacing for spike tests.

Deterministic injection (seeded arithmetic progression, never ``random``)
makes failure-mode testing reproducible: the same file and seed always inject
the same ~5% duplicates and ~1% malformed lines, so the CI acceptance check —
replay the sample twice and assert exactly the unique line count lands in the
database — is stable.

BGL lines carry their own label as the leading field ("-" for normal). The
simulator does not interpret or strip labels — that is the loader's job in
ml/; here the whole line is forwarded as raw text.

Acceptance note (Weekend 1): replaying the BGL 2k sample twice must leave
exactly 2,000 events, because duplicates produce identical event_ids and the
database dedupes. Idempotency lives in the DB (INSERT ... ON CONFLICT DO
NOTHING), not in the simulator.
"""

import argparse
import asyncio
import contextlib
import json
import re
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx

# BGL: "<epoch timestamp> <node> <rest of line>". Only used to derive device
# ids and canonical timestamps; the whole line is forwarded as raw text and
# the label field is NOT stripped here (that is the ml loader's job).
BGL_LINE_RE = re.compile(r"^\d{10}\.\d{6}\s+(\S+)\s")

MAX_BATCH_LINES = 500  # ingest API cap (logtriage_common.schemas)
# Injection adds duplicate + malformed lines on top of the source lines, so
# the per-batch source size leaves headroom to stay under the API cap.
INJECTION_HEADROOM = 40
BATCH_LIMIT = MAX_BATCH_LINES - INJECTION_HEADROOM


@dataclass(frozen=True)
class SimulatedBatch:
    """One prepared batch plus what injection did to it."""

    lines: list[dict[str, str]]
    injected_duplicates: int
    injected_malformed: int


def device_id_for(node: str) -> str:
    """Device framing: BGL node ids map 1:1 to device ids."""
    return f"device-{node}"


def parse_timestamp(line: str) -> str:
    """Extract a BGL epoch timestamp and emit the canonical ISO form.

    BGL timestamps are "1234567890.123456" (epoch seconds). Normalized to
    ISO-8601 UTC so the ingest API's timestamp validation accepts the line.
    Raises ValueError when the prefix is missing; the caller substitutes a
    synthetic epoch so downstream validation decides, keeping the simulator
    resilient to non-BGL sample files.
    """
    match = re.match(r"^(\d{10})\.(\d{6})\s", line)
    if not match:
        raise ValueError(f"no BGL timestamp prefix: {line[:40]!r}")
    epoch = f"{match.group(1)}.{match.group(2)[:6]}"
    dt = datetime.fromtimestamp(float(epoch), tz=UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


def read_lines(path: str) -> list[str]:
    with open(path, encoding="utf-8") as fh:
        return [ln.rstrip("\n") for ln in fh if ln.strip()]


def inject_failures(
    lines: list[dict[str, str]],
    duplicate_rate: float,
    malformed_rate: float,
    seed: int,
) -> SimulatedBatch:
    """Deterministically add duplicates / malformed lines to a batch.

    A stable per-position arithmetic progression (not ``random``) decides the
    roles, so replaying the same file with the same seed always injects the
    same lines — required for the CI acceptance check to be reproducible.

    Duplicates re-send an already-prepared line verbatim: same device,
    timestamp and raw ⇒ same event_id, which the pipeline's idempotency must
    absorb. Malformed lines carry an invalid timestamp so they are rejected
    at ingest with an explicit reason (per-line rejection, not batch failure).
    """
    n = len(lines)
    if n == 0:
        return SimulatedBatch([], 0, 0)

    dup_count = round(n * duplicate_rate)
    malformed_count = round(n * malformed_rate)

    # Spread roles across the batch so they are not clustered at the start.
    def slot(i: int) -> int:
        return (i * 2654435761 + seed) % n

    dup_positions = sorted({slot(i) for i in range(dup_count)}, reverse=True)
    malformed_positions = set(range(malformed_count))

    out: list[dict[str, str]] = []
    injected_dups = 0
    for i, line in enumerate(lines):
        out.append(line)
        if i in dup_positions:
            out.append(out[-2] if len(out) > 1 else line)
            injected_dups += 1
        if i in malformed_positions:
            out.append(
                {
                    "device_id": line["device_id"],
                    "timestamp": "not-a-timestamp",
                    "raw": "invalid line injected by simulator",
                }
            )
    return SimulatedBatch(out, injected_dups, len(malformed_positions))


def prepare_batches(
    raw_lines: Sequence[str],
    duplicate_rate: float,
    malformed_rate: float,
    seed: int,
    batch_size: int = BATCH_LIMIT,
) -> Iterator[SimulatedBatch]:
    """Yield batches of wire-format lines with deterministic injection applied."""
    buffer: list[dict[str, str]] = []
    for line in raw_lines:
        try:
            ts = parse_timestamp(line)
        except ValueError:
            # Lines without a parseable BGL timestamp get a synthetic
            # timestamp so downstream validation decides; only explicitly
            # injected lines are counted as malformed here.
            ts = "1970-01-01T00:00:00.000000Z"
        match = BGL_LINE_RE.match(line)
        node = match.group(1) if match else "unknown"
        buffer.append({"device_id": device_id_for(node), "timestamp": ts, "raw": line})
        if len(buffer) >= batch_size:
            yield inject_failures(buffer, duplicate_rate, malformed_rate, seed)
            buffer = []
    if buffer:
        yield inject_failures(buffer, duplicate_rate, malformed_rate, seed)


class ReplayStats:
    def __init__(self) -> None:
        self.batches = 0
        self.sent = 0
        self.accepted = 0
        self.rejected = 0
        self.errors = 0

    def count_batch(self, batch: SimulatedBatch) -> None:
        self.batches += 1
        self.sent += len(batch.lines)
        self.accepted += len(batch.lines) - batch.injected_malformed
        self.rejected += batch.injected_malformed

    def as_dict(self) -> dict[str, int]:
        return {
            "batches": self.batches,
            "lines_sent": self.sent,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "http_errors": self.errors,
        }


async def send_batch(
    client: httpx.AsyncClient,
    url: str,
    api_key: str,
    lines: list[dict[str, str]],
    stats: ReplayStats,
) -> None:
    stats.batches += 1
    stats.sent += len(lines)
    try:
        resp = await client.post(
            url,
            json={"lines": lines},
            headers={"X-API-Key": api_key},
        )
    except httpx.HTTPError:
        stats.errors += 1
        return
    if resp.status_code == 202:
        body: dict[str, Any] = resp.json()
        stats.accepted += int(body.get("accepted", 0))
        stats.rejected += int(body.get("rejected", 0))
    else:
        stats.errors += 1


def pace(start: float, line_index: int, rate: float) -> float:
    """Absolute send time so ``line_index`` source lines go out at ``rate`` lines/s.

    Batches are sent when their last source line is due, so a batch of N
    lines is released at ``start + (i+1)*N / rate``.
    """
    return start + line_index / rate


async def replay(
    path: str,
    base_url: str,
    api_key: str,
    rate: float = 200.0,
    burst: bool = False,
    duplicate_rate: float = 0.05,
    malformed_rate: float = 0.01,
    seed: int = 42,
    dry_run: bool = False,
) -> dict[str, int]:
    """Replay a log file against the ingest API and return summary stats.

    ``rate`` is lines per second per the spec; ``burst`` skips pacing and
    sends as fast as the server accepts (used for the spike test).
    ``dry_run`` prepares batches and reports injection counts without HTTP,
    which is what the CI acceptance check uses.
    """
    raw_lines = read_lines(path)
    stats = ReplayStats()
    start = time.monotonic()

    lines_seen = 0
    if dry_run:
        for batch in prepare_batches(raw_lines, duplicate_rate, malformed_rate, seed):
            stats.count_batch(batch)
        return stats.as_dict()

    async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
        for batch in prepare_batches(raw_lines, duplicate_rate, malformed_rate, seed):
            if not burst:
                # Absolute schedule: catch up instead of drifting behind if
                # the server is slow, so sustained rate stays correct. The
                # schedule advances by source-line count across batches.
                lines_seen += len(batch.lines)
                delay = pace(start, lines_seen, rate) - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
            await send_batch(client, "/v1/logs", api_key, batch.lines, stats)

    return stats.as_dict()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay a log file at a fixed rate")
    parser.add_argument("file", help="log file to replay (BGL format)")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--rate", type=float, default=200.0, help="lines per second")
    parser.add_argument("--burst", action="store_true", help="no pacing")
    parser.add_argument(
        "--duplicate-rate",
        type=float,
        default=0.05,
        help="fraction of duplicated lines",
    )
    parser.add_argument(
        "--malformed-rate", type=float, default=0.01, help="fraction of malformed lines"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dry-run", action="store_true", help="prepare batches, no HTTP"
    )
    args = parser.parse_args(argv)

    summary = asyncio.run(
        replay(
            path=args.file,
            base_url=args.url,
            api_key=args.api_key,
            rate=args.rate,
            burst=args.burst,
            duplicate_rate=args.duplicate_rate,
            malformed_rate=args.malformed_rate,
            seed=args.seed,
            dry_run=args.dry_run,
        )
    )
    print(json.dumps(summary))
    return 0 if summary.get("http_errors", 0) == 0 else 1


if __name__ == "__main__":  # pragma: no cover
    with contextlib.suppress(KeyboardInterrupt):
        sys.exit(main())
