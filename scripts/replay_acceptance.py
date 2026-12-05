"""Weekend-1 acceptance helper for the replay simulator.

Generates a synthetic BGL-format sample (2,000 lines, fixed content), runs the
simulator's batch preparation twice, and asserts:

1. The two preparations are byte-identical (deterministic injection).
2. Every line in the prepared batches yields a canonical event_id and the
   set of unique event_ids has exactly the expected size: source lines plus
   injected duplicates contribute one id each, malformed lines are rejected
   and contribute none.

This is the deterministic part of the acceptance criterion. The full check —
replaying against a running stack and asserting exactly 2,000 events in
Postgres — requires the parser worker and runs as an integration test;
nothing here claims that DB-level result has been measured.
"""

import sys
from collections.abc import Iterator, Sequence

from logtriage_common.identity import compute_event_id
from simulator.replay import BATCH_LIMIT, prepare_batches

SOURCE_LINES = 2000
NODES = [f"R0{i}-M1-N{i}" for i in range(4)]


def synthetic_bgl_lines(count: int = SOURCE_LINES) -> list[str]:
    """Deterministic BGL-shaped lines: <epoch>.<micros> <node> <body>."""
    lines: list[str] = []
    base_epoch = 1_117_848_520
    for i in range(count):
        epoch = base_epoch + i // 100
        micros = (i % 100) * 10_000
        node = NODES[i % len(NODES)]
        lines.append(f"{epoch}.{micros:06d} {node} 2005-06-03 sample body line {i}")
    return lines


def all_batches(
    lines: Sequence[str],
    duplicate_rate: float,
    malformed_rate: float,
    seed: int,
) -> Iterator[list[dict[str, str]]]:
    for batch in prepare_batches(lines, duplicate_rate, malformed_rate, seed):
        yield batch.lines


def run() -> int:
    lines = synthetic_bgl_lines()
    runs = [
        list(all_batches(lines, 0.05, 0.01, seed=42)),
        list(all_batches(lines, 0.05, 0.01, seed=42)),
    ]
    if runs[0] != runs[1]:
        print("FAIL: replay preparation is not deterministic", file=sys.stderr)
        return 1

    prepared = [ln for batch in runs[0] for ln in batch]
    malformed = sum(1 for ln in prepared if ln["timestamp"] == "not-a-timestamp")

    unique_ids: set[str] = set()
    for ln in prepared:
        try:
            unique_ids.add(
                compute_event_id(ln["device_id"], ln["timestamp"], ln["raw"])
            )
        except ValueError:
            continue  # malformed line: rejected at ingest, no event id

    expected_unique = len(set(lines))
    # Unique ids = distinct source lines; injected duplicates collapse onto
    # their original's id; malformed lines are rejected and contribute none.
    if len(unique_ids) != expected_unique:
        print(
            f"FAIL: expected {expected_unique} unique event ids, got {len(unique_ids)}",
            file=sys.stderr,
        )
        return 1

    print(
        f"replay-acceptance OK: {len(prepared)} prepared lines "
        f"({BATCH_LIMIT}-line batches), {malformed} malformed rejected, "
        f"{len(unique_ids)} unique event ids"
    )
    return 0


if __name__ == "__main__":
    sys.exit(run())
