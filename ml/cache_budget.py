"""Stage-3 LLM cache and daily budget.

Cache: keyed by template id, model version and a fingerprint of the event's
extracted parameters. Why the fingerprint: a template like
"reboot of node <n> failed, code <c>" masks parameters that can change the
label; caching on the template alone would return one answer for all of them.
The fingerprint makes the key exact (params that affect the verdict are part
of the key), which costs some hit rate on parameter-heavy templates — a
deliberate, measurable tradeoff over silently wrong answers.

The store is defined behind a small protocol so unit tests use an in-memory
fake and the worker wires a Postgres-backed implementation.

Budget: spend is accumulated per UTC day in one durable row. When the daily
euro cap is reached, `Budget.allow()` returns False and stage 3 is skipped
(the spec's fallback behaviour); the dashboard reads the flag from
`Budget.status()`.
"""

import contextlib
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Protocol

from pydantic_settings import BaseSettings, SettingsConfigDict


def _utc_today() -> date:
    return datetime.now(UTC).date()


class BudgetSettings(BaseSettings):
    """Stage-3 budget configuration; LOGTRIAGE_LLM_BUDGET_* env variables."""

    model_config = SettingsConfigDict(
        env_prefix="LOGTRIAGE_LLM_BUDGET_",
        env_file=".env",
        extra="ignore",
    )

    daily_cap_usd: float = 0.0  # 0 disables stage 3 entirely
    enabled: bool = True


class CacheStore(Protocol):
    """Minimal key/value contract the LLM cache needs."""

    def get(self, key: str) -> Mapping[str, object] | None: ...

    def put(self, key: str, value: Mapping[str, object]) -> None: ...


def cache_key(
    template_id: str, model_version: str, params: Mapping[str, object]
) -> str:
    """SHA-256 over template + model version + sorted params.

    Params are canonicalised (sorted keys, JSON) so two events with the same
    template and the same parameters share one cache entry regardless of the
    order the parser produced them in.
    """
    params_json = json.dumps(params, sort_keys=True, default=str)
    material = f"{template_id}|{model_version}|{params_json}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


@dataclass
class CachedVerdict:
    label: str
    confidence: float
    reason: str


def _coerce_confidence(raw: object) -> float:
    value = float(raw)  # type: ignore[arg-type]
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"cached confidence out of range: {value}")
    return value


def get_cached(store: CacheStore, key: str) -> CachedVerdict | None:
    """Return a validated cached verdict, or None (including bad rows: a
    corrupt cache entry must not crash the pipeline)."""
    row = store.get(key)
    if row is None:
        return None
    label = row.get("label")
    reason = row.get("reason")
    if not isinstance(label, str) or not label:
        return None
    try:
        confidence = _coerce_confidence(row.get("confidence", 0.0))
    except (TypeError, ValueError):
        return None
    return CachedVerdict(
        label=label,
        confidence=confidence,
        reason=reason if isinstance(reason, str) else "",
    )


def put_cached(
    store: CacheStore,
    key: str,
    label: str,
    confidence: float,
    reason: str,
) -> None:
    """Write a verdict to the cache. Failures are silent: the cache is an
    optimisation, never a correctness dependency."""
    with contextlib.suppress(Exception):
        store.put(
            key,
            {"label": label, "confidence": float(confidence), "reason": reason},
        )


class _MemStore:
    """In-memory CacheStore for tests and the eval script."""

    def __init__(self) -> None:
        self._rows: dict[str, dict[str, object]] = {}
        self.writes = 0

    def get(self, key: str) -> Mapping[str, object] | None:
        return self._rows.get(key)

    def put(self, key: str, value: Mapping[str, object]) -> None:
        self._rows[key] = dict(value)
        self.writes += 1


def memory_store() -> CacheStore:
    return _MemStore()


@dataclass
class BudgetStatus:
    day: date
    spent_usd: float
    cap_usd: float
    llm_calls: int
    over_cap: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "day": self.day.isoformat(),
            "spent_usd": self.spent_usd,
            "cap_usd": self.cap_usd,
            "llm_calls": self.llm_calls,
            "over_cap": self.over_cap,
        }


class SpendLedger(Protocol):
    """Durable per-day spend counters."""

    def get_spend(self, day: date) -> tuple[float, int]: ...

    def add_spend(self, day: date, cost_usd: float, calls: int) -> None: ...


class _MemLedger:
    def __init__(self) -> None:
        self._rows: dict[date, list[float]] = {}

    def get_spend(self, day: date) -> tuple[float, int]:
        cost, calls = self._rows.get(day, [0.0, 0])
        return cost, int(calls)

    def add_spend(self, day: date, cost_usd: float, calls: int) -> None:
        cost, count = self.get_spend(day)
        self._rows[day] = [cost + cost_usd, count + calls]


class Budget:
    """Daily euro/dollar cap over a durable spend ledger."""

    def __init__(
        self,
        settings: BudgetSettings | None = None,
        ledger: SpendLedger | None = None,
        today: Any = None,
    ) -> None:
        self.settings = settings or BudgetSettings()
        self.ledger: SpendLedger = ledger if ledger is not None else _MemLedger()
        self._today = today if today is not None else _utc_today

    def allow(self) -> bool:
        """False when stage 3 is disabled or the cap for today is reached."""
        if not self.settings.enabled or self.settings.daily_cap_usd <= 0.0:
            return False
        spent, _ = self.ledger.get_spend(self._today())
        return spent < self.settings.daily_cap_usd

    def record(self, cost_usd: float, calls: int = 1) -> None:
        self.ledger.add_spend(self._today(), cost_usd, calls)

    def status(self) -> BudgetStatus:
        today = self._today()
        spent, calls = self.ledger.get_spend(today)
        cap = self.settings.daily_cap_usd
        return BudgetStatus(
            day=today,
            spent_usd=round(spent, 8),
            cap_usd=cap,
            llm_calls=calls,
            over_cap=(cap > 0.0 and spent >= cap) or not self.settings.enabled,
        )
