"""SQLAlchemy 2.0 ORM models for the LogTriage Postgres schema.

Postgres is the only shared state in the system (ADR: queue is Redis Streams),
so these models are the single source of truth for the tables the Alembic
migration mirrors. Idempotency rules live in the constraints:

- events.event_id is the PK; inserts use ON CONFLICT DO NOTHING.
- predictions are unique per (event_id, model_version): a replayed message
  writes one prediction row, not two.
- llm_cache is keyed by the full cache key (template + model version + params
  fingerprint, ADR 0004); repeat template/params pairs never re-call the LLM.
"""

from datetime import date, datetime

import sqlalchemy as sa
from sqlalchemy import (
    BigInteger,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Event(Base):
    __tablename__ = "events"

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    device_id: Mapped[str] = mapped_column(String(256), nullable=False)
    ts: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    raw: Mapped[str] = mapped_column(Text, nullable=False)
    template_id: Mapped[str | None] = mapped_column(String(64))
    params: Mapped[dict[str, object] | None] = mapped_column(JSONB)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        Index("ix_events_device_ts", "device_id", "ts"),
        Index("ix_events_template", "template_id"),
    )


class Template(Base):
    __tablename__ = "templates"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    pattern: Mapped[str] = mapped_column(Text, nullable=False)
    first_seen: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"),
        primary_key=True,
        autoincrement=True,
    )
    event_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("events.event_id"), nullable=False
    )
    label: Mapped[str] = mapped_column(String(128), nullable=False)
    confidence: Mapped[float] = mapped_column(Numeric(6, 5), nullable=False)
    stage: Mapped[str] = mapped_column(
        String(16), nullable=False
    )  # baseline|embedding|llm
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    latency_ms: Mapped[float] = mapped_column(Numeric(10, 3), nullable=False)
    cost_usd: Mapped[float] = mapped_column(Numeric(12, 8), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        UniqueConstraint(
            "event_id", "model_version", name="uq_predictions_event_model"
        ),
        Index("ix_predictions_label_created", "label", "created_at"),
    )


class Incident(Base):
    __tablename__ = "incidents"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    device_id: Mapped[str] = mapped_column(String(256), nullable=False)
    template_id: Mapped[str] = mapped_column(String(64), nullable=False)
    label: Mapped[str] = mapped_column(String(128), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)  # open|resolved
    first_seen: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    last_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    event_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    summary: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (Index("ix_incidents_status_last_seen", "status", "last_seen"),)


class Feedback(Base):
    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("events.event_id"), nullable=False
    )
    correct_label: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class LlmCache(Base):
    """Cached stage-3 verdicts.

    Keyed by the SHA-256 cache_key over (template_id, model_version, canonical
    params): a template alone would mask parameter values that change the
    label. ``template_id``/``model_version`` stay as columns so cache hit rates
    per model version can be measured. See ml/cache_budget.py.
    """

    __tablename__ = "llm_cache"

    cache_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    template_id: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    label: Mapped[str] = mapped_column(String(128), nullable=False)
    confidence: Mapped[float] = mapped_column(Numeric(6, 5), nullable=False)
    reason: Mapped[str | None] = mapped_column(Text)


class LlmSpend(Base):
    """One row per UTC day: durable stage-3 spend for the daily budget cap.

    Multiple workers append concurrently, so the row is updated with an
    atomic SQL increment rather than a read-modify-write; the Postgres-backed
    ledger uses INSERT ... ON CONFLICT with cost = cost + excluded cost.
    """

    __tablename__ = "llm_spend"

    day: Mapped[date] = mapped_column(sa.Date, primary_key=True)
    cost_usd: Mapped[float] = mapped_column(Numeric(14, 8), nullable=False, default=0.0)
    llm_calls: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)


class Outbox(Base):
    """Transactional outbox: rows written inside the same DB transaction as
    the worker's results, then relayed to a Redis stream.

    A worker crash between "Postgres committed" and "XADD" would otherwise
    lose the downstream message (ack-after-commit alone is not enough for
    DB-to-stream hand-off). The relay scans unrelayed rows in primary-key
    order, publishes them, then marks them relayed; a crash before the mark
    replays the row, which is safe because consumers dedupe on event_id
    (at-least-once + idempotency).
    """

    __tablename__ = "outbox"

    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"),
        primary_key=True,
        autoincrement=True,
    )
    stream: Mapped[str] = mapped_column(String(128), nullable=False)
    # JSONB on Postgres; the sqlite variant exists only so unit tests can run
    # the relay logic without a live Postgres.
    payload: Mapped[dict[str, object]] = mapped_column(
        JSONB().with_variant(sa.JSON(), "sqlite"), nullable=False
    )
    relayed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        Index(
            "ix_outbox_pending",
            "id",
            postgresql_where=sa.text("relayed_at IS NULL"),
        ),
    )
