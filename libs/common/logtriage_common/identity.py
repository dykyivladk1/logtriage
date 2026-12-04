"""Canonical event identity for LogTriage.

event_id = SHA-256 over device_id + timestamp + raw line. The same log line sent
twice must always produce the same id — that is the whole basis of idempotency —
so normalization rules are explicit and tested rather than incidental.
"""

import hashlib
import re
from datetime import UTC, datetime

# ISO-8601 timestamps with explicit offsets or trailing Z. Naive timestamps are
# accepted and assumed UTC (documented assumption; BGL has no timezone info).
_TS_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?(?:Z|[+-]\d{2}:?\d{2})?$"
)

DOMAIN_SEP = b"\x1f"  # ASCII unit separator: cannot appear in log text fields


def normalize_timestamp(value: str) -> str:
    """Normalize an ISO-8601 timestamp string to UTC, e.g. 2026-01-02T03:04:05Z.

    Raises ValueError for missing/naive-without-rules input or malformed values.
    """
    if not value:
        raise ValueError("timestamp is required")
    raw = value.strip()
    if not _TS_RE.match(raw):
        raise ValueError(f"unrecognized timestamp format: {value!r}")
    ts = raw.replace(" ", "T").replace("Z", "+00:00")
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


def validate_device_id(device_id: str) -> str:
    """Return the canonical (trimmed) device id; raises on empty or too long."""
    if not device_id or not device_id.strip():
        raise ValueError("device_id is required")
    if len(device_id) > 256:
        raise ValueError("device_id too long (max 256)")
    return device_id.strip()


def validate_raw_line(raw: str) -> str:
    if raw is None or not raw.strip():
        raise ValueError("raw line is required")
    if "\x00" in raw or any(ord(c) < 32 and c not in "\t\n\r" for c in raw):
        raise ValueError("raw line contains control characters")
    if len(raw) > 65_536:
        raise ValueError("raw line too long (max 64 KiB)")
    return raw


def compute_event_id(device_id: str, timestamp: str, raw_line: str) -> str:
    """Deterministic event id over the canonical fields.

    The device id is normalized to its trimmed form before hashing, so the
    same device reported as "node-1 " and "node-1" yields one event id. The
    raw line is hashed as sent: only validation rejects unusable input, it
    never rewrites log text.

    Uses a domain separator between fields so that concatenation ambiguity is
    impossible: ("dev", "2026-01-01T00:00:00Z", "x") must never collide with a
    different split of the same byte string.
    """
    canonical_device = validate_device_id(device_id)
    ts = normalize_timestamp(timestamp)
    validate_raw_line(raw_line)
    payload = DOMAIN_SEP.join(
        part.encode("utf-8") for part in (canonical_device, ts, raw_line)
    )
    return hashlib.sha256(payload).hexdigest()
