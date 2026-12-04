"""Tests for the ingest schemas and batch validation behavior."""

import pytest
from pydantic import ValidationError

from logtriage_common.schemas import (
    MAX_BATCH_LINES,
    LogBatchInput,
    LogLineInput,
    split_batch,
)
from logtriage_common.settings import CommonSettings


def _line(
    device: str = "node-1", ts: str = "2026-01-02T03:04:05Z", raw: str = "ok"
) -> dict[str, str]:
    return {"device_id": device, "timestamp": ts, "raw": raw}


def test_line_event_id_matches_identity_module() -> None:
    line = LogLineInput(**_line())
    from logtriage_common.identity import compute_event_id

    assert line.canonical_event_id() == compute_event_id(
        "node-1", "2026-01-02T03:04:05Z", "ok"
    )


def test_parsed_timestamp_is_utc_aware() -> None:
    line = LogLineInput(**_line(ts="2026-01-02T04:04:05+01:00"))
    ts = line.parsed_timestamp()
    assert ts.utcoffset() is not None
    assert ts.isoformat().startswith("2026-01-02T03:04:05")


def test_split_batch_accepts_valid_and_reports_rejections() -> None:
    batch = LogBatchInput(
        lines=[
            _line(),
            _line(raw=""),  # invalid: empty raw
            _line(device="  node-2 "),
            _line(ts="garbage"),  # invalid: bad timestamp
        ]
    )
    events, rejected = split_batch(batch)
    assert len(events) == 2
    assert {r.index for r in rejected} == {1, 3}
    assert all(r.error for r in rejected)
    # Rejections are per-line; valid lines still get canonical event ids.
    assert len({e.event_id for e in events}) == 2


def test_split_batch_normalizes_device_and_timestamp() -> None:
    batch = LogBatchInput(
        lines=[_line(device="node-1 "), _line(ts="2026-01-02 03:04:05Z")]
    )
    events, rejected = split_batch(batch)
    assert not rejected
    assert events[0].device_id == "node-1"
    assert events[0].ts.isoformat().startswith("2026-01-02T03:04:05")
    assert events[0].event_id == events[1].event_id


def test_batch_size_cap_is_enforced() -> None:
    with pytest.raises(ValidationError):
        LogBatchInput(lines=[_line() for _ in range(MAX_BATCH_LINES + 1)])
    assert LogBatchInput(lines=[_line() for _ in range(MAX_BATCH_LINES)])


def test_batch_rejects_empty_and_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        LogBatchInput(lines=[])
    with pytest.raises(ValidationError):
        LogLineInput(**_line(), unexpected="nope")  # type: ignore[arg-type]


def test_settings_defaults_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOGTRIAGE_MAX_BATCH_LINES", "10")
    monkeypatch.setenv("LOGTRIAGE_API_KEY", "secret")
    settings = CommonSettings()
    assert settings.max_batch_lines == 10
    assert settings.api_key == "secret"
    assert settings.redis_url.startswith("redis://")
    # Cache is keyed per process; a fresh instance reflects env, not stale cache.
    monkeypatch.delenv("LOGTRIAGE_MAX_BATCH_LINES")
    assert CommonSettings().max_batch_lines == 500
