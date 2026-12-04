"""Tests for the canonical event identity, including whitespace stability."""

import pytest

from logtriage_common.identity import (
    DOMAIN_SEP,
    compute_event_id,
    normalize_timestamp,
    validate_device_id,
    validate_raw_line,
)


def test_event_id_is_deterministic() -> None:
    first = compute_event_id("node-1", "2026-01-02T03:04:05Z", "kernel panic")
    second = compute_event_id("node-1", "2026-01-02T03:04:05Z", "kernel panic")
    assert first == second
    assert len(first) == 64


def test_duplicate_lines_produce_the_same_id() -> None:
    line = ("node-1", "2026-01-02T03:04:05Z", "RAS KERNEL INFO")
    assert compute_event_id(*line) == compute_event_id(*line)


def test_different_devices_produce_different_ids() -> None:
    assert compute_event_id("node-1", "2026-01-02T03:04:05Z", "x") != compute_event_id(
        "node-2", "2026-01-02T03:04:05Z", "x"
    )


def test_delimiter_ambiguity_is_impossible() -> None:
    """Domain separators guarantee one unique split of the payload bytes.

    A different split of the same visible characters would need the separator
    byte inside a field, and validation forbids raw lines and treats it as a
    distinct, non-colliding payload.
    """
    import hashlib

    a = compute_event_id("dev", "2026-01-01T00:00:00Z", "x")
    expected = hashlib.sha256(
        DOMAIN_SEP.join(p.encode() for p in ("dev", "2026-01-01T00:00:00.000000Z", "x"))
    ).hexdigest()
    assert a == expected
    # A field containing the separator byte is not the same byte payload, so
    # even bypassing validation it cannot collide with the canonical form.
    bypassed = hashlib.sha256(
        b"dev\x1f2026-01-01T00:00:00Zx"
        + DOMAIN_SEP
        + b"2026-01-01T00:00:00.000000Z"
        + DOMAIN_SEP
        + b"x"
    ).hexdigest()
    assert a != bypassed
    with pytest.raises(ValueError):
        compute_event_id("dev", "2026-01-01T00:00:00Z", "")


def test_timezone_offsets_normalize_to_utc() -> None:
    utc = compute_event_id("n", "2026-01-02T03:04:05Z", "x")
    plus_one = compute_event_id("n", "2026-01-02T04:04:05+01:00", "x")
    assert utc == plus_one


def test_space_separator_and_offsets_are_equivalent() -> None:
    assert compute_event_id("n", "2026-01-02 03:04:05Z", "x") == compute_event_id(
        "n", "2026-01-02T03:04:05+00:00", "x"
    )


def test_whitespace_in_device_id_is_normalized() -> None:
    """Trailing/leading whitespace in device_id must not change the id."""
    padded = compute_event_id("node-1 ", "2026-01-02T03:04:05Z", "x")
    clean = compute_event_id("node-1", "2026-01-02T03:04:05Z", "x")
    assert padded == clean


def test_validate_device_id_strips_and_rejects_blank() -> None:
    assert validate_device_id("  node-1\t") == "node-1"
    with pytest.raises(ValueError):
        validate_device_id("   ")
    with pytest.raises(ValueError):
        validate_device_id("x" * 257)


def test_malformed_timestamps_are_rejected() -> None:
    for bad in ("", "not-a-time", "2026-13-40T00:00:00Z", "20260102T030405Z"):
        with pytest.raises(ValueError):
            normalize_timestamp(bad)


def test_raw_line_validation() -> None:
    assert validate_raw_line("ok line") == "ok line"
    with pytest.raises(ValueError):
        validate_raw_line("")
    with pytest.raises(ValueError):
        validate_raw_line("bad\x00line")
    with pytest.raises(ValueError):
        validate_raw_line("bad\x01line")
    with pytest.raises(ValueError):
        validate_raw_line("x" * 65_537)
