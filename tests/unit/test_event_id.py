import pytest
from logtriage_common import compute_event_id, validate_raw_line


class TestEventId:
    def test_deterministic_for_identical_input(self):
        a = compute_event_id("node-1", "2026-11-29T12:00:00Z", "kernel panic on cpu 3")
        b = compute_event_id("node-1", "2026-11-29T12:00:00Z", "kernel panic on cpu 3")
        assert a == b
        assert len(a) == 64

    def test_differs_when_any_field_differs(self):
        base = compute_event_id("dev", "2026-01-01T00:00:00Z", "line")
        assert compute_event_id("dev2", "2026-01-01T00:00:00Z", "line") != base
        assert compute_event_id("dev", "2026-01-01T00:00:01Z", "line") != base
        assert compute_event_id("dev", "2026-01-01T00:00:00Z", "line ") != base

    def test_delimiter_ambiguity(self):
        # With plain concatenation, dev="a", ts=T, raw="b|c" would collide with
        # dev="a|b". The unit separator inside each field makes this impossible.
        ts = "2026-01-01T00:00:00Z"
        a = compute_event_id("a", ts, "b|c")
        assert compute_event_id("a|b", ts, "c") != a

    def test_timezone_normalization(self):
        # +01:00 and Z forms of the same instant must produce the same id.
        a = compute_event_id("d", "2026-01-01T00:00:00Z", "x")
        b = compute_event_id("d", "2026-01-01T01:00:00+01:00", "x")
        c = compute_event_id("d", "2026-01-01 01:00:00+01:00", "x")
        assert a == b == c

    def test_naive_timestamp_assumed_utc(self):
        a = compute_event_id("d", "2026-01-01T00:00:00", "x")
        b = compute_event_id("d", "2026-01-01T00:00:00Z", "x")
        assert a == b

    def test_invalid_timestamps(self):
        for bad in ("", "not-a-time", "2026-01-01"):
            with pytest.raises(ValueError):
                compute_event_id("d", bad, "x")


class TestValidation:
    def test_empty_raw_rejected(self):
        with pytest.raises(ValueError, match="raw line is required"):
            validate_raw_line("")

    def test_null_bytes_rejected(self):
        with pytest.raises(ValueError, match="control characters"):
            validate_raw_line("ok\x00bad")

    def test_oversized_line_rejected(self):
        with pytest.raises(ValueError, match="too long"):
            validate_raw_line("x" * 65_537)

    def test_duplicate_events_same_id(self):
        ids = {
            compute_event_id("n1", "2026-11-29T10:00:00Z", "same line")
            for _ in range(5)
        }
        assert len(ids) == 1
