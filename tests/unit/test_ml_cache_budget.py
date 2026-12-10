"""Stage-3 cache and daily budget tests (in-memory fakes, no network/DB)."""

import pytest

from ml.cache_budget import (
    Budget,
    BudgetSettings,
    cache_key,
    get_cached,
    memory_store,
    put_cached,
)


class TestCacheKey:
    def test_same_inputs_same_key(self) -> None:
        a = cache_key("t1", "glm-4.5-air", {"node": 3})
        b = cache_key("t1", "glm-4.5-air", {"node": 3})
        assert a == b
        assert len(a) == 64

    def test_different_params_change_the_key(self) -> None:
        # the whole point of the params fingerprint: a template alone would
        # collide events whose masked parameters change the label
        assert cache_key("t1", "m", {"code": 1}) != cache_key("t1", "m", {"code": 2})

    def test_param_order_is_canonicalised(self) -> None:
        first = cache_key("t", "m", {"a": 1, "b": 2})
        second = cache_key("t", "m", {"b": 2, "a": 1})
        assert first == second

    def test_different_template_or_model_version_change_the_key(self) -> None:
        assert cache_key("t1", "m", {}) != cache_key("t2", "m", {})
        assert cache_key("t1", "m1", {}) != cache_key("t1", "m2", {})


class TestCacheStore:
    def test_roundtrip(self) -> None:
        store = memory_store()
        key = cache_key("t", "m", {})
        assert get_cached(store, key) is None
        put_cached(store, key, "KER", 0.9, "reason")
        verdict = get_cached(store, key)
        assert verdict is not None
        assert verdict.label == "KER"
        assert verdict.confidence == pytest.approx(0.9)
        assert verdict.reason == "reason"

    def test_corrupt_rows_return_none_not_crash(self) -> None:
        store = memory_store()
        key = cache_key("t", "m", {})
        store.put(key, {"label": "", "confidence": 0.5, "reason": ""})
        assert get_cached(store, key) is None
        store.put(key, {"label": "KER", "confidence": 5.0, "reason": ""})
        assert get_cached(store, key) is None
        store.put(key, {"label": "KER", "confidence": "not-a-number", "reason": ""})
        assert get_cached(store, key) is None
        store.put(key, {"confidence": 0.5})
        assert get_cached(store, key) is None

    def test_put_failure_is_silent(self) -> None:
        class BrokenStore:
            def get(self, key: str) -> dict[str, object] | None:
                return None

            def put(self, key: str, value: dict[str, object]) -> None:
                raise OSError("disk full")

        # a cache write failure must never break the pipeline
        put_cached(BrokenStore(), "k", "KER", 0.9, "r")


class TestBudget:
    def _budget(self, cap: float, **overrides: object) -> Budget:
        today = overrides.pop("today", None)
        settings = BudgetSettings(daily_cap_usd=cap, **overrides)  # type: ignore[arg-type]
        return Budget(settings=settings, today=today)

    def test_zero_cap_disables_stage3(self) -> None:
        assert self._budget(0.0).allow() is False

    def test_disabled_flag_disables_stage3(self) -> None:
        assert self._budget(10.0, enabled=False).allow() is False

    def test_under_cap_allowed_then_blocked(self) -> None:
        budget = self._budget(1.0)
        assert budget.allow() is True
        budget.record(0.4)
        assert budget.allow() is True
        budget.record(0.6)
        assert budget.allow() is False

    def test_spending_resets_by_day(self) -> None:
        current = ["2026-12-10"]

        def today() -> object:
            return current[0]

        budget = self._budget(1.0, today=today)
        budget.record(1.0)
        assert budget.allow() is False  # 2026-12-10: cap reached
        current[0] = "2026-12-11"
        assert budget.allow() is True  # fresh UTC day resets the cap

    def test_status_reports_spend_and_over_cap(self) -> None:
        budget = self._budget(2.0)
        budget.record(0.25, calls=3)
        status = budget.status()
        assert status.spent_usd == pytest.approx(0.25)
        assert status.llm_calls == 3
        assert status.over_cap is False
        assert status.as_dict()["over_cap"] is False
        budget.record(2.0)
        assert budget.status().over_cap is True

    def test_disabled_status_flags_over_cap(self) -> None:
        status = self._budget(5.0, enabled=False).status()
        assert status.over_cap is True
        assert status.spent_usd == 0.0

    def test_ledger_is_shared_and_durable_contract(self) -> None:
        # two Budget objects over the same ledger see the same spend: this is
        # the property the Postgres-backed ledger must preserve across workers
        from ml.cache_budget import _MemLedger

        ledger = _MemLedger()
        first = Budget(settings=BudgetSettings(daily_cap_usd=1.0), ledger=ledger)
        second = Budget(settings=BudgetSettings(daily_cap_usd=1.0), ledger=ledger)
        first.record(0.6)
        assert second.allow() is True
        second.record(0.6)
        assert first.allow() is False
        assert second.allow() is False
