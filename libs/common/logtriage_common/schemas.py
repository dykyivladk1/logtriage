"""Pydantic schemas for the ingest API and stream payloads.

The wire format is one batch of log lines. Validation happens at the edge
(ingest-api); each line either becomes a canonical event or a rejected entry
with a reason, so the operator sees exactly what was dropped and why.
"""

from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field

from logtriage_common.identity import (
    compute_event_id,
    normalize_timestamp,
    validate_device_id,
    validate_raw_line,
)

MAX_BATCH_LINES = 500


class LogLineInput(BaseModel):
    """One raw log line as sent by a device or the replay simulator."""

    model_config = ConfigDict(extra="forbid")

    device_id: str
    timestamp: str
    raw: str

    def parsed_timestamp(self) -> datetime:
        """Timestamp normalized to UTC, as a timezone-aware datetime."""
        normalized = normalize_timestamp(self.timestamp)
        return datetime.strptime(  # noqa: DTZ007 - strptime yields naive UTC here
            normalized, "%Y-%m-%dT%H:%M:%S.%fZ"
        ).replace(tzinfo=UTC)

    def canonical_event_id(self) -> str:
        """Deterministic event id over normalized device/timestamp fields."""
        return compute_event_id(self.device_id, self.timestamp, self.raw)


class RejectedLine(BaseModel):
    """A line the ingest API refused, with the validation error."""

    model_config = ConfigDict(extra="forbid")

    index: int
    error: str


class LogBatchInput(BaseModel):
    """Batch of up to MAX_BATCH_LINES lines; fewer lines are fine."""

    model_config = ConfigDict(extra="forbid")

    lines: list[LogLineInput] = Field(min_length=1, max_length=MAX_BATCH_LINES)


class LogBatchResponse(BaseModel):
    """202 response: counts plus per-line rejection reasons."""

    model_config = ConfigDict(extra="forbid")

    accepted: int
    rejected: int
    event_ids: list[str]
    rejected_lines: list[RejectedLine] = Field(default_factory=list)


class StreamEvent(BaseModel):
    """Payload published to the logs.raw Redis stream.

    Carries the trace context so a single trace can span ingest → parser →
    classifier → incident stages.
    """

    model_config = ConfigDict(extra="forbid")

    event_id: str
    device_id: str
    ts: datetime
    raw: str
    trace_context: str | None = None


def split_batch(batch: LogBatchInput) -> tuple[list[StreamEvent], list[RejectedLine]]:
    """Validate every line and split a batch into canonical events and rejections.

    Per-line failure never rejects the whole batch: the response reports the
    exact indices that failed, which is what the simulator's malformed-line
    injection relies on.
    """
    events: list[StreamEvent] = []
    rejected: list[RejectedLine] = []
    for index, line in enumerate(batch.lines):
        try:
            raw = validate_raw_line(line.raw)
            device_id = validate_device_id(line.device_id)
            events.append(
                StreamEvent(
                    event_id=line.canonical_event_id(),
                    device_id=device_id,
                    ts=line.parsed_timestamp(),
                    raw=raw,
                )
            )
        except ValueError as exc:
            rejected.append(RejectedLine(index=index, error=str(exc)))
    return events, rejected
