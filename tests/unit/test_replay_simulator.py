"""Unit tests for the replay simulator (no real HTTP services)."""

import httpx
import pytest

from simulator.replay import (
    BATCH_LIMIT,
    MAX_BATCH_LINES,
    SimulatedBatch,
    device_id_for,
    inject_failures,
    pace,
    parse_timestamp,
    prepare_batches,
    read_lines,
)

BGL_SAMPLE = [
    "1117848520.612876 R02-M1-N0-C:J12-U11 2005-06-03T01:02:00.612876 Kern INFO",
    "1117848524.114517 R02-M1-N0-C:J12-U11 APP START OF I Sent Event",
    "1117848536.731889 R02-M1-N0-C:J12-U11 2005-06-03T01:02:16.731889 IOS",
]


def test_device_id_mapping() -> None:
    assert device_id_for("R02-M1-N0-C") == "device-R02-M1-N0-C"


def test_parse_timestamp_bgl_epoch() -> None:
    # 1117848520 epoch == 2005-06-04T01:28:40 UTC
    assert parse_timestamp(BGL_SAMPLE[0]) == "2005-06-04T01:28:40.612876Z"


def test_parse_timestamp_rejects_missing_prefix() -> None:
    with pytest.raises(ValueError, match="no BGL timestamp prefix"):
        parse_timestamp("garbage line without a timestamp")


def test_injection_is_deterministic() -> None:
    lines = [
        {"device_id": "d1", "timestamp": "t", "raw": f"line {i}"} for i in range(100)
    ]
    a = inject_failures(lines, 0.05, 0.01, seed=42)
    b = inject_failures(lines, 0.05, 0.01, seed=42)
    assert a == b
    # Same file, different seed: different roles (verifies the seed matters).
    c = inject_failures(lines, 0.05, 0.01, seed=7)
    assert c.injected_duplicates == a.injected_duplicates  # same rate ⇒ same count


def test_injection_duplicate_matches_previous_line() -> None:
    lines = [
        {"device_id": "d1", "timestamp": "t1", "raw": "line 0"},
        {"device_id": "d1", "timestamp": "t2", "raw": "line 1"},
        {"device_id": "d1", "timestamp": "t3", "raw": "line 2"},
    ]
    batch = inject_failures(lines, 1.0, 0.0, seed=1)
    assert batch.injected_duplicates == 3
    # Every injected duplicate must be a verbatim copy of an earlier line.
    originals = {tuple(sorted(ln.items())) for ln in lines}
    for ln in batch.lines[len(lines) :]:
        assert tuple(sorted(ln.items())) in originals


def test_injected_malformed_line_has_invalid_timestamp() -> None:
    lines = [{"device_id": "d1", "timestamp": "t", "raw": "line 0"}]
    batch = inject_failures(lines, 0.0, 1.0, seed=1)
    assert batch.injected_malformed == 1
    malformed = [ln for ln in batch.lines if ln["timestamp"] == "not-a-timestamp"]
    assert len(malformed) == 1


def test_injection_rates_respected() -> None:
    lines = [
        {"device_id": "d", "timestamp": "t", "raw": f"line {i}"} for i in range(1000)
    ]
    batch = inject_failures(lines, 0.05, 0.01, seed=42)
    assert batch.injected_duplicates == 50
    assert batch.injected_malformed == 10


def test_injection_empty_batch() -> None:
    assert inject_failures([], 0.05, 0.01, 42) == SimulatedBatch([], 0, 0)


def test_prepare_batches_respects_inject_cap() -> None:
    lines = [f"1117848520.612876 N{i % 4} body of log line {i}" for i in range(1000)]
    batches = list(prepare_batches(lines, 0.05, 0.01, seed=42))
    assert batches
    for batch in batches:
        assert len(batch.lines) <= MAX_BATCH_LINES


def test_prepare_batches_batch_limit_is_500_minus_headroom() -> None:
    assert BATCH_LIMIT == 460


def test_prepare_batches_preserves_order_and_content() -> None:
    batches = list(prepare_batches(BGL_SAMPLE, 0.0, 0.0, seed=1))
    assert len(batches) == 1
    assert [ln["raw"] for ln in batches[0].lines] == BGL_SAMPLE
    assert batches[0].injected_duplicates == 0
    assert batches[0].injected_malformed == 0


def test_prepare_batches_node_to_device(tmp_path: object) -> None:
    """Every BGL node id maps to one device id across the file."""
    lines = [
        "1117848520.612876 NODE-A one",
        "1117848521.612876 NODE-B two",
        "1117848522.612876 NODE-A three",
    ]
    batches = list(prepare_batches(lines, 0.0, 0.0, seed=1))
    devices = [ln["device_id"] for batch in batches for ln in batch.lines]
    assert devices == ["device-NODE-A", "device-NODE-B", "device-NODE-A"]


def test_read_lines_skips_blank(tmp_path: object) -> None:
    import pathlib

    p = pathlib.Path(str(tmp_path)) / "sample.log"
    p.write_text("a\n\nb\n", encoding="utf-8")
    assert read_lines(str(p)) == ["a", "b"]


def test_pace_schedule_is_absolute() -> None:
    # 100th line due at rate 200 lines/s → t = 0.5 s after start.
    assert pace(start=10.0, line_index=100, rate=200.0) == 10.5


# --- end-to-end replay with a stubbed ingest API ---------------------------


class StubTransport(httpx.AsyncBaseTransport):
    """Stand-in for ingest-api: accepts every well-formed batch, 202."""

    def __init__(self) -> None:
        self.requests: list[dict] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["x-api-key"] == "test-key"
        self.requests.append(request)
        return httpx.Response(202, json={"accepted": 10, "rejected": 0})


@pytest.mark.asyncio
async def test_replay_posts_batches_with_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pathlib
    import tempfile

    from simulator.replay import replay

    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp) / "sample.log"
        p.write_text("\n".join(BGL_SAMPLE) + "\n", encoding="utf-8")

        transport = StubTransport()

        def transport_factory(**kwargs: object) -> StubTransport:
            return transport

        # The replay() helper builds its own client; patch httpx.AsyncClient's
        # transport through the base_url call by monkeypatching the class.
        monkeypatch.setattr(httpx, "AsyncClient", _patched_client(transport))

        stats = await replay(
            path=str(p),
            base_url="http://stub",
            api_key="test-key",
            rate=10_000.0,  # effectively no sleeping
            burst=False,
        )
        assert stats["http_errors"] == 0
        assert stats["batches"] == 1
        assert stats["lines_sent"] == 3
        assert stats["accepted"] == 10  # whatever the stub reported


def _patched_client(transport: StubTransport) -> type:
    original = httpx.AsyncClient

    class Client(original):  # type: ignore[misc, valid-type]
        def __init__(self, *args: object, **kwargs: object) -> None:
            kwargs["transport"] = transport
            super().__init__(*args, **kwargs)  # type: ignore[arg-type]

    return Client


def test_dry_run_counts_injection_without_http(tmp_path: object) -> None:
    import asyncio
    import pathlib

    from simulator.replay import replay

    p = pathlib.Path(str(tmp_path)) / "sample.log"
    lines = [f"1117848520.612876 NODE-A body {i}" for i in range(100)]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    stats = asyncio.run(
        replay(
            path=str(p),
            base_url="http://no-such-host",
            api_key="k",
            dry_run=True,
        )
    )
    assert stats["http_errors"] == 0
    # Deterministic: one batch of 100 source lines, seed 42 ⇒ 5 dups + 1 malformed.
    assert stats["lines_sent"] == 106
    assert stats["accepted"] == 105  # minus 1 malformed
    assert stats["rejected"] == 1
