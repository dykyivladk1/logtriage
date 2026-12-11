"""Unit tests for the cascade routing logic (stub stages, no ML deps, no LLM)."""

from typing import Any

import numpy as np
import pytest

from ml.cache_budget import Budget, BudgetSettings, cache_key, memory_store
from ml.cascade import (
    STAGE_BASELINE,
    STAGE_EMBEDDING,
    STAGE_LLM,
    Cascade,
    CascadeDecision,
    SklearnStage1,
)
from ml.embeddings import KnnIndex
from ml.llm import Stage3Result


class StubStage1:
    def __init__(self, label: str, confidence: float) -> None:
        self.label = label
        self.confidence = confidence
        self.calls = 0

    def predict_proba_one(self, text: str) -> Any:
        self.calls += 1
        return type("S1", (), {"label": self.label, "confidence": self.confidence})()


class StubEncoder:
    name = "stub"
    dim = 4

    def __init__(self, vectors: dict[str, list[float]] | None = None) -> None:
        self.vectors = vectors or {}
        self.calls = 0

    def encode(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        return np.asarray(
            [self.vectors.get(t, [1.0, 0.0, 0.0, 0.0]) for t in texts],
            dtype=np.float32,
        )


class StubLlm:
    """Minimal stand-in matching the cascade's usage of LlmClient."""

    class _Settings:
        model = "stub-model"

    def __init__(self, label: str = "KERN", confidence: float = 0.95) -> None:
        self.settings = self._Settings()
        self.label = label
        self.confidence = confidence
        self.calls = 0

    def classify(
        self, text: str, fallback_label: str, neighbours: Any = None
    ) -> Stage3Result:
        self.calls += 1
        return Stage3Result(
            label=self.label,
            confidence=self.confidence,
            reason="stub",
            low_confidence=False,
            llm_calls=1,
            breaker_open=False,
            model_version=self.settings.model,
        )


def make_knn(labels: list[str]) -> KnnIndex:
    """One-hot-ish index: each row gets its own direction."""
    dim = max(len(labels), 4)
    vectors = np.zeros((len(labels), dim), dtype=np.float32)
    for i in range(len(labels)):
        vectors[i, i] = 1.0
    return KnnIndex(vectors, labels)


def make_cascade(
    stage1: StubStage1,
    knn_labels: list[str],
    llm: StubLlm | None = None,
    budget: Budget | None = None,
    cache_store: Any | None = None,
    tau1: float = 0.9,
    tau2: float = 0.8,
) -> Cascade:
    return Cascade(
        stage1=stage1,
        knn=make_knn(knn_labels),
        encoder=StubEncoder({"query": [0.0, 1.0, 0.0, 0.0]}),
        llm=llm or StubLlm(),
        budget=budget or Budget(BudgetSettings(daily_cap_usd=10.0)),
        cache_store=cache_store,
        tau1=tau1,
        tau2=tau2,
        k=2,
    )


@pytest.mark.unit
def test_stage1_accepts_confident_lines() -> None:
    stage1 = StubStage1("normal", 0.99)
    cascade = make_cascade(stage1, ["normal", "KERN"])
    decision = cascade.classify("reboot failed")
    assert decision.stage == STAGE_BASELINE
    assert decision.label == "normal"
    assert decision.confidence == pytest.approx(0.99)
    assert stage1.calls == 1
    assert cascade.encoder.calls == 0  # never encoded
    assert cascade.llm.calls == 0


@pytest.mark.unit
def test_stage2_accepts_when_vote_share_reaches_tau2() -> None:
    stage1 = StubStage1("normal", 0.5)  # below tau1
    # KERN occupies two of the k=2 neighbour slots, both along the query
    # direction, so the vote is unambiguous (2/2 for KERN).
    vectors = np.asarray(
        [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 1.0, 0, 0]], dtype=np.float32
    )
    knn = KnnIndex(vectors, ["normal", "KERN", "KERN"])
    cascade = Cascade(
        stage1=stage1,
        knn=knn,
        encoder=StubEncoder({"query": [0.0, 1.0, 0.0, 0.0]}),
        llm=StubLlm(),
        budget=Budget(BudgetSettings(daily_cap_usd=10.0)),
        tau1=0.9,
        tau2=0.5,
        k=2,
    )
    decision = cascade.classify("query", "query")
    assert decision.stage == STAGE_EMBEDDING
    assert decision.label == "KERN"
    assert decision.confidence == pytest.approx(1.0)
    assert cascade.llm.calls == 0


@pytest.mark.unit
def test_falls_through_to_llm_when_both_stages_unsure() -> None:
    stage1 = StubStage1("normal", 0.3)
    llm = StubLlm(label="KERN", confidence=0.9)
    cascade = make_cascade(stage1, ["normal", "KERN", "APPREAD"], llm=llm, tau2=0.99)
    decision = cascade.classify("mystery line", "tpl-1")
    assert decision.stage == STAGE_LLM
    assert decision.label == "KERN"
    assert llm.calls == 1
    assert decision.low_confidence is False
    assert decision.total_latency_ms >= decision.stage1_latency_ms


@pytest.mark.unit
def test_llm_verdict_is_cached_and_cache_hit_skips_the_call() -> None:
    stage1 = StubStage1("normal", 0.3)
    llm = StubLlm()
    store = memory_store()
    cascade = make_cascade(
        stage1, ["normal", "KERN"], llm=llm, cache_store=store, tau2=0.99
    )
    first = cascade.classify("line", "tpl-1")
    assert first.stage == STAGE_LLM and first.cached is False
    second = cascade.classify("line", "tpl-1")
    assert second.stage == STAGE_LLM and second.cached is True
    assert second.label == first.label
    assert llm.calls == 1  # only one real LLM call


@pytest.mark.unit
def test_cache_key_distinguishes_params() -> None:
    assert cache_key("t", "m", {"code": 1}) != cache_key("t", "m", {"code": 2})
    assert cache_key("t", "m", {"a": 1, "b": 2}) == cache_key(
        "t", "m", {"b": 2, "a": 1}
    )


@pytest.mark.unit
def test_budget_block_falls_back_to_stage1_with_low_confidence() -> None:
    stage1 = StubStage1("normal", 0.4)
    llm = StubLlm()
    budget = Budget(BudgetSettings(daily_cap_usd=0.0))  # disabled = blocked
    cascade = make_cascade(
        stage1, ["normal", "KERN"], llm=llm, budget=budget, tau2=0.99
    )
    decision = cascade.classify("line", "tpl-1")
    assert decision.stage == STAGE_BASELINE
    assert decision.label == "normal"
    assert decision.low_confidence is True
    assert decision.budget_blocked is True
    assert llm.calls == 0


@pytest.mark.unit
def test_llm_failure_falls_back_deterministically() -> None:
    stage1 = StubStage1("normal", 0.4)

    class FailingLlm(StubLlm):
        def classify(
            self, text: str, fallback_label: str, neighbours: Any = None
        ) -> Stage3Result:
            self.calls += 1
            return Stage3Result(
                label=fallback_label,
                confidence=0.0,
                reason="stage 3 failed after 3 call(s): down",
                low_confidence=True,
                llm_calls=3,
                breaker_open=False,
                error="down",
                model_version=self.settings.model,
            )

    llm = FailingLlm()
    cascade = make_cascade(stage1, ["normal", "KERN"], llm=llm, tau2=0.99)
    decision = cascade.classify("line", "tpl-1")
    assert decision.stage == STAGE_BASELINE
    assert decision.label == "normal"
    assert decision.low_confidence is True


@pytest.mark.unit
def test_tau_validation() -> None:
    stage1 = StubStage1("normal", 1.0)
    with pytest.raises(ValueError, match="tau1"):
        make_cascade(stage1, ["normal"], tau1=1.5)


@pytest.mark.unit
def test_sklearn_stage1_adapter() -> None:
    class FakePipeline:
        def predict_proba(self, texts: list[str]) -> list[list[float]]:
            return [[0.2, 0.8]]

    adapter = SklearnStage1(FakePipeline(), ["normal", "KERN"])
    result = adapter.predict_proba_one("line")
    assert result.label == "KERN"
    assert result.confidence == pytest.approx(0.8)


@pytest.mark.unit
def test_decision_carries_stage_evidence() -> None:
    stage1 = StubStage1("normal", 0.5)
    cascade = make_cascade(stage1, ["normal", "KERN", "KERN"], tau2=0.5)
    decision = cascade.classify("query", "query")
    assert isinstance(decision, CascadeDecision)
    assert decision.stage1 is not None
    assert decision.stage1_latency_ms >= 0.0
    assert decision.stage2_vote_share is not None
