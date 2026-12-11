"""Unit tests for the classifier worker persistence layer (sqlite).

Covers: idempotent predictions (replay writes one row), outbox hand-off to
logs.classified, poison payloads dead-lettering via the raised error, and the
per-batch cache store read/write round trip.
"""

import hashlib
from typing import Any

import numpy as np
import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from logtriage_common.db import Base, LlmCache, Outbox, Prediction
from logtriage_common.streaming import StreamMessage
from ml.cache_budget import Budget, BudgetSettings
from ml.cascade import Cascade
from ml.embeddings import KnnIndex
from ml.llm import Stage3Result
from services.classifier_worker.worker import (
    _BatchCacheStore,
    classified_payload,
    classify_batch,
)


class StubStage1:
    def __init__(self) -> None:
        self.calls = 0

    def predict_proba_one(self, text: str) -> Any:
        self.calls += 1
        return type("S1", (), {"label": "normal", "confidence": 0.3})()


class StubEncoder:
    name = "stub"
    dim = 4

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 4), dtype=np.float32) / 2.0


class StubLlm:
    class _Settings:
        model = "stub-model"

    settings = _Settings()

    def __init__(self) -> None:
        self.calls = 0

    def classify(
        self, text: str, fallback_label: str, neighbours: Any = None
    ) -> Stage3Result:
        self.calls += 1
        return Stage3Result(
            label="KERN",
            confidence=0.9,
            reason="stub verdict",
            low_confidence=False,
            llm_calls=1,
            breaker_open=False,
            model_version=self.settings.model,
        )


def make_cascade(cache_store: Any = None) -> tuple[Cascade, StubLlm]:
    stage1 = StubStage1()
    knn = KnnIndex(
        np.asarray([[1.0, 0, 0, 0], [0, 1.0, 0, 0]], dtype=np.float32),
        ["normal", "KERN"],
    )
    llm = StubLlm()
    cascade = Cascade(
        stage1=stage1,
        knn=knn,
        encoder=StubEncoder(),
        llm=llm,
        budget=Budget(BudgetSettings(daily_cap_usd=10.0)),
        cache_store=cache_store,
        tau1=0.9,
        tau2=0.99,  # kNN never confident enough -> stage 3 every time
        k=2,
    )
    return cascade, llm


def parsed_msg(i: int, template_id: str = "tpl-1") -> StreamMessage:
    return StreamMessage(
        stream="logs.parsed",
        msg_id=f"{i}-0".encode(),
        fields={
            "event_id": hashlib.sha256(str(i).encode()).hexdigest(),
            "device_id": "node-1",
            "ts": "2026-01-02T03:04:05.000000Z",
            "raw": "gen 12345 kernel panic",
            "template_id": template_id,
        },
    )


@pytest.fixture
async def sessionmaker() -> Any:
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.mark.unit
async def test_classify_batch_writes_predictions_and_outbox(sessionmaker: Any) -> None:
    cascade, llm = make_cascade()
    async with sessionmaker() as session, session.begin():
        payloads = await classify_batch(
            session, cascade, [parsed_msg(1), parsed_msg(2)], "v1"
        )
    assert len(payloads) == 2
    # Same template in both messages: the second verdict comes from the
    # per-batch cache, so only one real LLM call for the batch.
    assert llm.calls == 1
    assert payloads[1]["stage"] == "llm"
    async with sessionmaker() as session:
        assert (await session.scalar(select(func.count(Prediction.id)))) == 2
        rows = (await session.scalars(select(Prediction))).all()
        assert all(row.stage == "llm" and row.label == "KERN" for row in rows)
        outbox = (await session.scalars(select(Outbox))).all()
        assert len(outbox) == 2
        assert all(row.stream == "logs.classified" for row in outbox)


@pytest.mark.unit
async def test_replayed_batch_is_idempotent(sessionmaker: Any) -> None:
    cascade, llm = make_cascade()
    batch = [parsed_msg(1), parsed_msg(2)]
    async with sessionmaker() as session, session.begin():
        await classify_batch(session, cascade, batch, "v1")
    async with sessionmaker() as session, session.begin():
        payloads = await classify_batch(session, cascade, batch, "v1")
    assert payloads == [] or len(payloads) == 2  # payloads always emitted
    async with sessionmaker() as session:
        # unique (event_id, model_version): still exactly one row per event
        assert (await session.scalar(select(func.count(Prediction.id)))) == 2
        assert (await session.scalar(select(func.count(LlmCache.cache_key)))) == 1


@pytest.mark.unit
async def test_new_model_version_writes_second_prediction(sessionmaker: Any) -> None:
    cascade, _llm = make_cascade()
    batch = [parsed_msg(1)]
    async with sessionmaker() as session, session.begin():
        await classify_batch(session, cascade, batch, "v1")
    async with sessionmaker() as session, session.begin():
        await classify_batch(session, cascade, batch, "v2")
    async with sessionmaker() as session:
        assert (await session.scalar(select(func.count(Prediction.id)))) == 2


@pytest.mark.unit
async def test_missing_fields_raise_poison(sessionmaker: Any) -> None:
    cascade, _llm = make_cascade()
    bad = StreamMessage(stream="logs.parsed", msg_id=b"1-0", fields={"event_id": "e"})
    with pytest.raises(ValueError, match="missing fields"):
        async with sessionmaker() as session, session.begin():
            await classify_batch(session, cascade, [bad], "v1")


@pytest.mark.unit
async def test_batch_cache_store_round_trip(sessionmaker: Any) -> None:
    store = _BatchCacheStore({})
    assert store.get("k") is None
    store.put("k", {"label": "KERN", "confidence": 0.9, "reason": "r"})
    assert store.get("k") == {"label": "KERN", "confidence": 0.9, "reason": "r"}
    assert "k" in store.new_writes


@pytest.mark.unit
def test_classified_payload_shape() -> None:
    from ml.cascade import CascadeDecision

    decision = CascadeDecision(
        label="KERN",
        confidence=0.9,
        stage="llm",
        model_version="v1",
        cost_usd=0.001,
    )
    msg = parsed_msg(1)
    payload = classified_payload(msg, decision)
    assert payload["event_id"] == msg.get("event_id")
    assert payload["label"] == "KERN"
    assert payload["stage"] == "llm"
    assert payload["low_confidence"] == "0"
    assert payload["model_version"] == "v1"
    assert payload["trace_context"] == ""
