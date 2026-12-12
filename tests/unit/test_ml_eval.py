"""Unit tests for the eval command (stubbed stages, mocked LLM, no network)."""

import json
from typing import Any

import numpy as np
import pytest

from ml.bgl import BglRecord
from ml.cache_budget import Budget, BudgetSettings, memory_store
from ml.cascade import SklearnStage1
from ml.embeddings import KnnIndex
from ml.eval import (
    MockTransport,
    _build_confusion,
    build_llm,
    metrics_for_rows,
    run_eval,
)
from ml.llm import LlmClient, LlmSettings
from ml.splits import Split


def make_records(n: int = 40) -> list[BglRecord]:
    """Synthetic BGL-shaped records with two classes and growing timestamps."""
    records: list[BglRecord] = []
    for i in range(n):
        alert = i % 2 == 0
        label = "KERN" if alert else "normal"
        text = f"kernel tlb error {i}" if alert else f"info heartbeat {i}"
        records.append(
            BglRecord(
                device_id=f"device-N{i % 4}",
                timestamp_epoch=1_117_848_516.0 + i,
                label=label,
                text=text,
                raw=f"1117848516.{i:06d} R02-M-N0-J {label} KERN {text}",
            )
        )
    return records


def make_split(n: int = 40) -> Split:
    # 70/15/15 over n rows in timestamp order.
    n_train, n_val = int(n * 0.7), int(n * 0.15)
    return Split(
        train=list(range(n_train)),
        val=list(range(n_train, n_train + n_val)),
        test=list(range(n_train + n_val, n)),
    )


class PerfectStage1:
    """Stage 1 that is always right with high confidence (baseline oracle)."""

    def __init__(self, records: list[BglRecord]) -> None:
        self._by_text = {r.text: r.label for r in records}

    def predict_proba_one(self, text: str) -> Any:
        return type("S1", (), {"label": self._by_text[text], "confidence": 0.99})()


class RoundRobinStage1:
    """Stage 1 unsure on half the rows (forces the lower stages to run)."""

    def __init__(self, records: list[BglRecord]) -> None:
        self._by_text = {r.text: r.label for r in records}
        self.calls = 0

    def predict_proba_one(self, text: str) -> Any:
        self.calls += 1
        idx = int(text.split()[-1])
        if idx % 2 == 1:
            return type("S1", (), {"label": self._by_text[text], "confidence": 0.2})()
        return type("S1", (), {"label": self._by_text[text], "confidence": 0.99})()


class LabeledEncoder:
    """Encoder putting even rows (KERN) and odd rows (normal) in fixed directions."""

    name = "stub"
    dim = 4

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 4), dtype=np.float32)
        for i, text in enumerate(texts):
            out[i, 0 if int(text.split()[-1]) % 2 == 0 else 1] = 1.0
        return out


def make_knn(records: list[BglRecord], train_idx: list[int]) -> KnnIndex:
    vectors = np.zeros((len(train_idx), 4), dtype=np.float32)
    labels = []
    for row, i in enumerate(train_idx):
        vectors[row, 0 if records[i].label == "KERN" else 1] = 1.0
        labels.append(records[i].label)
    return KnnIndex(vectors, labels)


@pytest.mark.unit
def test_confusion_matrix_counts_all_cells() -> None:
    matrix = _build_confusion(["a", "a", "b"], ["a", "b", "b"])
    assert matrix == {"a": {"a": 1, "b": 1}, "b": {"a": 0, "b": 1}}


@pytest.mark.unit
def test_metrics_for_rows_reports_per_class_and_unseen() -> None:
    result = metrics_for_rows(
        "baseline",
        labels=["a", "a", "b"],
        preds=["a", "b", "b"],
        templates=["t1", "t1", "unseen-t"],
        train_templates={"t1"},
        latencies_ms=[1.0, 2.0, 3.0],
    )
    assert result.n_rows == 3
    assert result.per_class["a"]["recall"] == pytest.approx(0.5)
    assert result.per_class["b"]["recall"] == pytest.approx(1.0)
    assert result.confusion["a"]["b"] == 1
    assert result.unseen_template_n == 1
    assert result.unseen_template_macro_f1 == pytest.approx(1.0)
    assert result.latency_ms_p50 == pytest.approx(2.0)
    assert result.llm_calls_per_1000 is None


@pytest.mark.unit
def test_metrics_stage_shares_and_cost() -> None:
    result = metrics_for_rows(
        "cascade",
        labels=["a", "a"],
        preds=["a", "a"],
        templates=["t", "t"],
        train_templates=set(),
        latencies_ms=[1.0, 2.0],
        llm_calls=[0, 1],
        costs=[0.0, 0.002],
        stages=["baseline", "llm"],
        cache_hits=1,
    )
    assert result.stage_shares == {"baseline": 0.5, "llm": 0.5}
    assert result.llm_calls_per_1000 == pytest.approx(500.0)
    assert result.cost_per_1000_usd == pytest.approx(1.0)
    assert result.cache_hits == 1


@pytest.mark.unit
def test_metrics_empty_rows_raises() -> None:
    with pytest.raises(ValueError, match="no rows"):
        metrics_for_rows("x", [], [], [], set(), [])


@pytest.mark.unit
def test_run_eval_uses_identical_rows_and_reports_all_approaches() -> None:
    records = make_records(40)
    split = make_split(40)
    golden = split.test[: len(split.test) // 2]
    llm = LlmClient(
        settings=LlmSettings(model="stub"),
        transport=MockTransport(label="KERN"),
        classes=["normal", "KERN"],
    )
    budget = Budget(BudgetSettings(daily_cap_usd=10.0))
    report = run_eval(
        records,
        split,
        stage1=_stage1(records),
        encoder=LabeledEncoder(),
        knn=make_knn(records, split.train),
        llm=llm,
        budget=budget,
        tau2=0.99,  # force stage 3 so the LLM path is exercised
        cache_store=memory_store(),
        subset="golden",
        golden_indices=golden,
        model_version="testv1",
        mock_llm=True,
    )
    assert report.subset == "golden"
    assert report.subset_size == len(golden)
    assert report.mock_llm is True
    assert set(report.approaches) == {"baseline", "embeddings", "llm_only", "cascade"}
    for result in report.approaches.values():
        assert result.n_rows == len(golden)
    # golden rows are the second half of test (higher timestamps), even => KERN
    assert report.approaches["baseline"].macro_f1 == pytest.approx(1.0)
    assert report.approaches["cascade"].stage_shares is not None
    assert report.config["model_version"] == "testv1"
    # golden subset only => full-test cheap results present
    assert set(report.full_test_cheap) == {"baseline", "embeddings"}
    assert report.full_test_cheap["baseline"].n_rows == len(split.test)


class _AsPipeline:
    """Duck-typed stand-in for the calibrated sklearn pipeline."""

    def __init__(self, stage1: Any) -> None:
        self._stage1 = stage1

    def predict_proba(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            result = self._stage1.predict_proba_one(text)
            row = [0.05, 0.05]
            row[0 if result.label == "normal" else 1] = result.confidence
            out.append(row)
        return out


def _stage1(records: list[BglRecord]) -> SklearnStage1:
    return SklearnStage1(_AsPipeline(PerfectStage1(records)), ["normal", "KERN"])


@pytest.mark.unit
def test_run_eval_rejects_golden_indices_outside_test() -> None:
    records = make_records(40)
    split = make_split(40)
    with pytest.raises(ValueError, match="outside the test split"):
        run_eval(
            records,
            split,
            stage1=_stage1(records),
            encoder=LabeledEncoder(),
            knn=make_knn(records, split.train),
            llm=LlmClient(
                settings=LlmSettings(model="stub"),
                transport=MockTransport(),
                classes=["normal", "KERN"],
            ),
            subset="golden",
            golden_indices=[0],  # a train row
        )


@pytest.mark.unit
def test_run_eval_rejects_unknown_subset() -> None:
    records = make_records(40)
    split = make_split(40)
    with pytest.raises(ValueError, match="subset"):
        run_eval(
            records,
            split,
            stage1=_stage1(records),
            encoder=LabeledEncoder(),
            knn=make_knn(records, split.train),
            llm=LlmClient(
                settings=LlmSettings(model="stub"),
                transport=MockTransport(),
                classes=["normal", "KERN"],
            ),
            subset="bogus",
        )


@pytest.mark.unit
def test_run_eval_full_test_subset_and_cache_ablation() -> None:
    records = make_records(40)
    split = make_split(40)
    # Unsure stage 1 (0.2 confidence) + kNN rows orthogonal to the encoder's
    # query directions => every row falls through to stage 3, which is what
    # the cache ablation needs to observe.
    unsure = SklearnStage1(
        _AsPipeline(
            type(
                "Unsure",
                (),
                {
                    "_by_text": {r.text: r.label for r in records},
                    "predict_proba_one": lambda self, text: type(
                        "S1", (), {"label": self._by_text[text], "confidence": 0.2}
                    )(),
                },
            )()
        ),
        ["normal", "KERN"],
    )
    # train vectors along dims 2/3, queries along dims 0/1: mixed votes
    orthogonal_vectors = np.zeros((len(split.train), 4), dtype=np.float32)
    orthogonal_labels = []
    for row, i in enumerate(split.train):
        orthogonal_vectors[row, 2 if records[i].label == "KERN" else 3] = 1.0
        orthogonal_labels.append(records[i].label)
    knn = KnnIndex(orthogonal_vectors, orthogonal_labels)
    encoder = LabeledEncoder()
    llm = LlmClient(
        settings=LlmSettings(model="stub"),
        transport=MockTransport(label="KERN"),
        classes=["normal", "KERN"],
    )
    budget = Budget(BudgetSettings(daily_cap_usd=10.0))
    # identical rows twice, once with cache, once without (ablation pair)
    store = memory_store()
    with_cache = run_eval(
        records,
        split,
        stage1=unsure,
        encoder=encoder,
        knn=knn,
        llm=llm,
        budget=budget,
        tau2=0.99,
        cache_store=store,
        subset="full_test",
        model_version="v",
    )
    without_cache = run_eval(
        records,
        split,
        stage1=unsure,
        encoder=encoder,
        knn=knn,
        llm=LlmClient(
            settings=LlmSettings(model="stub"),
            transport=MockTransport(label="KERN"),
            classes=["normal", "KERN"],
        ),
        budget=Budget(BudgetSettings(daily_cap_usd=10.0)),
        tau2=0.99,
        cache_store=None,
        subset="full_test",
        model_version="v",
    )
    assert with_cache.subset == "full_test"
    assert with_cache.full_test_cheap == {}
    # every cascade row reaches stage 3 here; with a cache the repeats are hits
    assert with_cache.approaches["cascade"].cache_hits is not None
    assert with_cache.approaches["cascade"].cache_hits > 0
    assert without_cache.approaches["cascade"].cache_hits == 0
    assert without_cache.approaches["cascade"].llm_calls_per_1000 == pytest.approx(
        1000.0
    )
    # cache must not change the labels, only the calls/cost
    assert (
        with_cache.approaches["cascade"].macro_f1
        == without_cache.approaches["cascade"].macro_f1
    )
    # cache ablation: hits reduce real LLM calls per 1k lines
    assert (
        with_cache.approaches["cascade"].llm_calls_per_1000
        < without_cache.approaches["cascade"].llm_calls_per_1000
    )


@pytest.mark.unit
def test_build_llm_requires_key_or_mock() -> None:
    with pytest.raises(RuntimeError, match="api_key"):
        build_llm(mock=False, settings=LlmSettings(api_key=""))
    client = build_llm(mock=True, settings=LlmSettings(api_key=""), classes=["normal"])
    assert client.transport is not None


@pytest.mark.unit
def test_report_serializes_to_json() -> None:
    records = make_records(40)
    split = make_split(40)
    report = run_eval(
        records,
        split,
        stage1=_stage1(records),
        encoder=LabeledEncoder(),
        knn=make_knn(records, split.train),
        llm=LlmClient(
            settings=LlmSettings(model="stub"),
            transport=MockTransport(),
            classes=["normal", "KERN"],
        ),
        subset="full_test",
        model_version="v",
    )
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["subset"] == "full_test"
    assert payload["test_size"] == len(split.test)
    assert set(payload["approaches"]) == {
        "baseline",
        "embeddings",
        "llm_only",
        "cascade",
    }
