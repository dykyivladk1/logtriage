"""Three-stage classifier cascade: baseline -> embeddings kNN -> LLM.

Routing rules (spec, "Classification cascade"):

- Stage 1 (baseline, ~free): accept when its calibrated max probability is
  >= tau1.
- Stage 2 (kNN, milliseconds): accept when the neighbour vote share is
  >= tau2.
- Stage 3 (LLM): everything the cheap stages could not decide. Verdicts are
  cached by template + model version + params fingerprint; the daily budget
  cap and the circuit breaker in the LLM client can skip stage 3, in which
  case the line falls back to the stage-1 label with low_confidence=True so
  the pipeline never stalls.

Every outcome carries the stage evidence the classifier worker persists:
which stages ran, their confidences, latency, cost and whether the answer
came from the cache or the fallback. tau1/tau2 are tuned later on the
validation set (plan step 16); here they are plain constructor parameters.

Unit tests inject stub stages; no sklearn/sentence-transformers/LLM network
usage happens in tests.
"""

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from ml.cache_budget import (
    Budget,
    cache_key,
    get_cached,
    put_cached,
)
from ml.embeddings import KnnIndex
from ml.llm import LlmClient, Stage3Result

# Stage names persisted in predictions.stage.
STAGE_BASELINE = "baseline"
STAGE_EMBEDDING = "embedding"
STAGE_LLM = "llm"


@dataclass(frozen=True)
class Stage1Stub:
    """What stage 1 returns for one line (real impl wraps the sklearn pipeline)."""

    label: str
    confidence: float


class Stage1Model(Protocol):
    def predict_proba_one(self, text: str) -> Stage1Stub: ...


class SklearnStage1:
    """Adapter around a fitted calibrated pipeline (ml/baseline)."""

    def __init__(self, pipeline: Any, classes: list[str]) -> None:
        self._pipeline = pipeline
        self._classes = classes

    def predict_proba_one(self, text: str) -> Stage1Stub:
        proba = self._pipeline.predict_proba([text])[0]
        best = max(range(len(proba)), key=lambda i: proba[i])
        return Stage1Stub(label=self._classes[best], confidence=float(proba[best]))


@dataclass
class CascadeDecision:
    """Full routing outcome for one line."""

    label: str = ""
    confidence: float = 0.0
    stage: str = ""  # baseline | embedding | llm
    low_confidence: bool = False
    cached: bool = False
    stage1: Stage1Stub | None = None
    stage2_vote_share: float | None = None
    stage3: Stage3Result | None = None
    stage1_latency_ms: float = 0.0
    stage2_latency_ms: float = 0.0
    cost_usd: float = 0.0
    llm_calls: int = 0
    breaker_open: bool = False
    budget_blocked: bool = False
    model_version: str = ""
    # neighbour texts for the stage-3 prompt / eval provenance
    neighbours: list[str] = field(default_factory=list)

    @property
    def total_latency_ms(self) -> float:
        total = self.stage1_latency_ms + self.stage2_latency_ms
        if self.stage3 is not None:
            total += self.stage3.latency_ms
        return total


class Cascade:
    """Routes one line through the cheapest stage that is confident enough."""

    def __init__(
        self,
        stage1: Stage1Model,
        knn: KnnIndex,
        encoder: Any,
        llm: LlmClient,
        budget: Budget,
        cache_store: Any | None = None,
        tau1: float = 0.9,
        tau2: float = 0.8,
        k: int = 10,
        template_of: Any = None,
        clock: Any = time.perf_counter,
    ) -> None:
        if not 0.0 <= tau1 <= 1.0 or not 0.0 <= tau2 <= 1.0:
            raise ValueError("tau1/tau2 must be probabilities in [0, 1]")
        if k <= 0:
            raise ValueError("k must be positive")
        self.stage1 = stage1
        self.knn = knn
        self.encoder = encoder
        self.llm = llm
        self.budget = budget
        self.cache_store = cache_store
        self.tau1 = tau1
        self.tau2 = tau2
        self.k = k
        self._template_of = template_of
        self._clock = clock

    def classify(
        self,
        text: str,
        template_id: str = "",
        params: dict[str, Any] | None = None,
        model_version: str = "",
    ) -> CascadeDecision:
        """Classify one line's feature text (never containing the label).

        ``template_id``/``params`` come from the parser worker; the cache key
        includes the params fingerprint so parameter values that change the
        verdict are not collapsed into one answer.
        """
        decision = CascadeDecision(model_version=model_version)
        started = self._clock()
        s1 = self.stage1.predict_proba_one(text)
        decision.stage1_latency_ms = (self._clock() - started) * 1000.0
        decision.stage1 = s1

        if s1.confidence >= self.tau1:
            decision.label = s1.label
            decision.confidence = s1.confidence
            decision.stage = STAGE_BASELINE
            return decision

        # Stage 2: encode and vote over labelled train neighbours.
        started = self._clock()
        vector = self.encoder.encode([text])[0]
        prediction = self.knn.predict(vector, k=self.k)
        decision.stage2_latency_ms = (self._clock() - started) * 1000.0
        decision.stage2_vote_share = prediction.vote_share

        if prediction.vote_share >= self.tau2:
            decision.label = prediction.label
            decision.confidence = prediction.vote_share
            decision.stage = STAGE_EMBEDDING
            return decision

        # Stage 3: cache first, budget gate, then the LLM client (which owns
        # retries, the circuit breaker and the stage-1 fallback).
        return self._stage3(text, template_id, params or {}, s1, prediction, decision)

    def _stage3(
        self,
        text: str,
        template_id: str,
        params: dict[str, Any],
        s1: Stage1Stub,
        prediction: Any,
        decision: CascadeDecision,
    ) -> CascadeDecision:
        decision.neighbours = list(prediction.neighbour_labels)
        key = cache_key(template_id, self.llm.settings.model, params)

        if self.cache_store is not None:
            cached = get_cached(self.cache_store, key)
            if cached is not None:
                decision.label = cached.label
                decision.confidence = cached.confidence
                decision.stage = STAGE_LLM
                decision.cached = True
                return decision

        if not self.budget.allow():
            decision.label = s1.label
            decision.confidence = s1.confidence
            decision.stage = STAGE_BASELINE
            decision.low_confidence = True
            decision.budget_blocked = True
            return decision

        result = self.llm.classify(
            text,
            fallback_label=s1.label,
            neighbours=decision.neighbours,
        )
        decision.stage3 = result
        decision.llm_calls = result.llm_calls
        decision.breaker_open = result.breaker_open
        decision.cost_usd = result.cost_usd
        if result.low_confidence:
            # fallback path: keep the deterministic stage-1 answer
            decision.label = s1.label
            decision.confidence = s1.confidence
            decision.stage = STAGE_BASELINE
            decision.low_confidence = True
            return decision

        decision.label = result.label
        decision.confidence = result.confidence
        decision.stage = STAGE_LLM
        if self.cache_store is not None and template_id:
            # Cache only successful LLM verdicts; failures/fallbacks must not
            # poison the cache.
            put_cached(
                self.cache_store,
                key,
                result.label,
                result.confidence,
                result.reason,
            )
        return decision
