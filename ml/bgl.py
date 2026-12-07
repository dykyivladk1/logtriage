"""BGL dataset loader.

Reads BGL (Loghub) log lines and produces ML-ready records with labels
carried separately from feature text. The BGL label is the leading field of
each line ("-" = normal, otherwise an alert category); it must NEVER be part
of a model's input features, so the loader strips it here and returns label
and feature text as separate fields.

No real dataset files are committed: the loader runs on files the operator
downloads from Loghub, plus synthetic BGL-shaped fixtures in tests. There is
no real company data in this repo.
"""

import re
from dataclasses import dataclass

# BGL line: "<epoch> <node> <alert category> <alert kind> <rest...>" for
# alerts, and "<epoch> <node> - - <rest...>" for normal lines. The alert
# category is the class label per Loghub's BGL README; "-" means normal.
BGL_RE = re.compile(
    r"^(?P<epoch>\d{10}\.\d{6})\s+(?P<node>\S+)\s+(?P<label>-|[A-Z][A-Z0-9]*)\s+"
    r"(?P<kind>\S+)\s+(?P<message>.*)$"
)

NORMAL_LABEL = "normal"


@dataclass(frozen=True)
class BglRecord:
    """One parsed log line: label separate from feature text."""

    device_id: str
    timestamp_epoch: float
    label: str
    # Feature text WITHOUT the label fields. This is what every model sees.
    text: str
    raw: str


def parse_bgl_line(line: str) -> BglRecord | None:
    """Parse one BGL line, or return None for lines that do not match the format.

    The feature text starts AFTER the alert category/kind fields, so the
    label cannot leak into model features even if a downstream stage forgets
    to strip it.
    """
    match = BGL_RE.match(line.rstrip("\n"))
    if not match:
        return None
    label = match.group("label")
    if label == "-":
        label = NORMAL_LABEL
    # The second field ("kind") carries e.g. "TERM" / "KERN" context but is
    # part of the label block per the BGL format; excluded from features too.
    text = match.group("message").strip()
    return BglRecord(
        device_id=f"device-{match.group('node')}",
        timestamp_epoch=float(match.group("epoch")),
        label=label,
        text=text,
        raw=line.rstrip("\n"),
    )


def parse_bgl_file(path: str) -> list[BglRecord]:
    """Parse a BGL log file; unmatched lines are skipped and counted by callers."""
    records: list[BglRecord] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            record = parse_bgl_line(line)
            if record is not None:
                records.append(record)
    return records
