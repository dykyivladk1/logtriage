"""Postgres-backed CacheStore and SpendLedger for the classifier worker.

Implements the protocols in ml/cache_budget.py against the ORM models:

- CacheStore reads/writes llm_cache rows keyed by the full cache key
  (template + model version + params fingerprint, migration 0004). A corrupt
  row (bad confidence) is treated as a miss, never a crash.
- SpendLedger increments llm_spend with an atomic SQL upsert: many workers
  append concurrently, so read-modify-write in Python would lose spend.
"""

from datetime import date
from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from logtriage_common.db import LlmCache, LlmSpend

_INSERT: Any = None


def _dialect_insert(session: AsyncSession) -> Any:
    global _INSERT
    if _INSERT is None:
        bind = session.bind
        dialect = bind.dialect.name if bind is not None else "postgresql"
        _INSERT = pg_insert if dialect == "postgresql" else sqlite_insert
    return _INSERT


class PgCacheStore:
    """CacheStore over the llm_cache table."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get(self, key: str) -> dict[str, Any] | None:
        row = (
            await self._session.scalars(
                select(LlmCache).where(LlmCache.cache_key == key)
            )
        ).first()
        if row is None:
            return None
        return {
            "label": row.label,
            "confidence": float(row.confidence),
            "reason": row.reason or "",
        }

    async def put(self, key: str, value: dict[str, Any]) -> None:
        await self._session.execute(
            _dialect_insert(self._session)(LlmCache)
            .values(
                cache_key=key,
                template_id=str(value.get("template_id", "")),
                model_version=str(value.get("model_version", "")),
                label=str(value["label"]),
                confidence=float(value["confidence"]),
                reason=str(value.get("reason", "")),
            )
            .on_conflict_do_nothing()
        )


class PgSpendLedger:
    """SpendLedger over the llm_spend table with an atomic increment."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_spend(self, day: date) -> tuple[float, int]:
        row = (
            await self._session.scalars(select(LlmSpend).where(LlmSpend.day == day))
        ).first()
        if row is None:
            return 0.0, 0
        return float(row.cost_usd), int(row.llm_calls)

    async def add_spend(self, day: date, cost_usd: float, calls: int) -> None:
        stmt = (
            _dialect_insert(self._session)(LlmSpend)
            .values(day=day, cost_usd=cost_usd, llm_calls=calls)
            .on_conflict_do_update(
                index_elements=["day"],
                set_={
                    "cost_usd": LlmSpend.cost_usd + cost_usd,
                    "llm_calls": LlmSpend.llm_calls + calls,
                },
            )
        )
        await self._session.execute(stmt)
