"""Unit tests for the validation-only tau sweep (no network, stub stages)."""

import json
from typing import Any

import numpy as np
import pytest
from sklearn.metrics import f1_score

from ml.bgl import BglRecord
from ml.cache_budget import Budget, BudgetSettings, memory_store
from ml.cascade import Cascade
from ml.embeddings import KnnIndex
from ml.llm import LlmClient, LlmSettings
from ml.splits import Split
from ml.tune_thresholds import (
    RowStages,
    SweepPoint,
    collect_val_stages,
    fetch_stage3_verdicts,
    llm_only_val_macro_f1,
    pareto_frontier,
    route_row,
    select_thresholds,
    sweep_thresholds,
)


def make_records(n: int = 40) -> list[BglRecord]:
    records: list[BglRecord] = []
    for i in range(n):
        label = "KERN" if i % 2 == 0 else "normal"
        text = f"kernel tlb error {i}" if label == "KERN" else f"info heartbeat {i}"
        records.append(
            BglRecord(
                device_id=f"device-N{i % 4}",
                timestamp_epoch=1_117_848_516.0 + i,
                label=label,
                text=text,
                raw=f"1117848516.{i:06d} R02-M-N0-J {label} {text}",
            )
        )
    return records


def make_split(n: int = 40) -> Split:
    n_train, n_val = int(n * 0.7), int(n * 0.15)
    return Split(
        train=list(range(n_train)),
        val=list(range(n_train, n_train + n_val)),
        test=list(range(n_train + n_val, n)),
    )


class SureStage1:
    def __init__(self, records: list[BglRecord]) -> None:
        self._by_text = {r.text: r.label for r in records}

    def predict_proba_one(self, text: str) -> Any:
        return type("S1", (), {"label": self._by_text[text], "confidence": 0.99})()


class UnsureStage1:
    def __init__(self, records: list[BglRecord]) -> None:
        self._by_text = {r.text: r.label for r in records}

    def predict_proba_one(self, text: str) -> Any:
        return type("S1", (), {"label": self._by_text[text], "confidence": 0.2})()


class DirectionalEncoder:
    name = "stub"
    dim = 4

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 4), dtype=np.float32)
        for i, text in enumerate(texts):
            out[i, 0 if int(text.split()[-1]) % 2 == 0 else 1] = 1.0
        return out


def make_knn(records: list[BglRecord], train_idx: list[int]) -> KnnIndex:
    # train vectors along dims 2/3 while the encoder places queries on dims
    # 0/1, so kNN votes are mixed and rows genuinely fall through to stage 3
    vectors = np.zeros((len(train_idx), 4), dtype=np.float32)
    labels = []
    for row, i in enumerate(train_idx):
        vectors[row, 2 if records[i].label == "KERN" else 3] = 1.0
        labels.append(records[i].label)
    return KnnIndex(vectors, labels)


def make_cascade(
    records: list[BglRecord],
    llm_label: str = "KERN",
    cache: Any = None,
) -> Cascade:
    llm = LlmClient(
        settings=LlmSettings(model="stub"),
        transport=_MockTransport(llm_label),
        classes=["normal", "KERN"],
    )
    return Cascade(
        stage1=UnsureStage1(records),
        knn=make_knn(records, make_split(40).train),
        encoder=DirectionalEncoder(),
        llm=llm,
        budget=Budget(BudgetSettings(daily_cap_usd=10.0)),
        cache_store=cache,
        tau1=1.0,
        tau2=1.0,
        k=10,
    )


class _MockTransport:
    def __init__(self, label: str) -> None:
        self.label = label

    def complete_json(self, system: str, prompt: str) -> str:
        return json.dumps(
            {
                "label": self.label,
                "confidence": 0.9,
                "reason": "mock (not a real measurement)",
            }
        )


@pytest.mark.unit
def test_route_row_respects_thresholds() -> None:
    row = RowStages(
        text="x",
        label="KERN",
        template="t",
        s1_label="KERN",
        s1_confidence=0.95,
        knn_label="normal",
        vote_share=0.9,
    )
    verdict = None
    # confident stage 1 wins regardless of tau1 below it
    label, stage = route_row(row, tau1=0.9, tau2=0.8, verdict=verdict)
    assert (label, stage) == ("KERN", "baseline")
    # tau1 above the confidence pushes to stage 2
    label, stage = route_row(row, tau1=0.99, tau2=0.8, verdict=verdict)
    assert (label, stage) == ("normal", "embedding")
    # tau2 above the vote share pushes to stage 3 -> needs a verdict
    with pytest.raises(ValueError, match="no verdict"):
        route_row(row, tau1=0.99, tau2=0.99, verdict=None)
    verdict = type("V", (), {"label": "KERN", "low_confidence": False})()
    label, stage = route_row(row, tau1=0.99, tau2=0.99, verdict=verdict)
    assert (label, stage) == ("KERN", "llm")


@pytest.mark.unit
def test_route_row_low_confidence_falls_back_to_stage1() -> None:
    row = RowStages(
        text="x",
        label="KERN",
        template="t",
        s1_label="normal",
        s1_confidence=0.1,
        knn_label="normal",
        vote_share=0.0,
    )
    verdict = type("V", (), {"label": "KERN", "low_confidence": True})()
    label, stage = route_row(row, tau1=0.9, tau2=0.8, verdict=verdict)
    assert (label, stage) == ("normal", "baseline")


@pytest.mark.unit
def test_collect_val_stages_uses_validation_rows_only() -> None:
    records = make_records(40)
    split = make_split(40)
    rows = collect_val_stages(
        records,
        split,
        SureStage1(records),
        DirectionalEncoder(),
        make_knn(records, split.train),
        k=10,
    )
    assert len(rows) == len(split.val)
    assert [r.text for r in rows] == [records[i].text for i in split.val]
    # stage 1 is a perfect oracle here
    assert all(r.s1_confidence == pytest.approx(0.99) for r in rows)


@pytest.mark.unit
def test_fetch_stage3_verdicts_uses_cache_for_repeats() -> None:
    records = make_records(40)
    split = make_split(40)
    rows = collect_val_stages(
        records,
        split,
        UnsureStage1(records),
        DirectionalEncoder(),
        make_knn(records, split.train),
        k=10,
    )
    cache = memory_store()
    cascade = make_cascade(records, cache=cache)
    verdicts = fetch_stage3_verdicts(rows, cascade, model_version="v")
    assert len(verdicts) == len(rows)  # unsure stage 1 + weak votes: all fall through
    # two distinct templates: the first occurrence of each is fresh, any
    # repeat of the same template within the pass is a cache hit
    seen: set[str] = set()
    for idx, row in enumerate(rows):
        if row.template in seen:
            assert verdicts[idx].cached, f"row {idx} should be a cache hit"
        else:
            assert not verdicts[idx].cached, f"row {idx} should be fresh"
            seen.add(row.template)
    # a second pass over the same rows hits the cache everywhere
    cascade2 = make_cascade(records, cache=cache)
    verdicts2 = fetch_stage3_verdicts(rows, cascade2, model_version="v")
    assert all(v.cached for v in verdicts2.values())
    # cached and fresh verdicts agree on labels (cache must not change labels)
    assert {i: v.label for i, v in verdicts.items()} == {
        i: v.label for i, v in verdicts2.items()
    }


@pytest.mark.unit
def test_sweep_counts_fresh_calls_only_and_prefers_low_cost() -> None:
    records = make_records(40)
    split = make_split(40)
    rows = collect_val_stages(
        records,
        split,
        UnsureStage1(records),
        DirectionalEncoder(),
        make_knn(records, split.train),
        k=10,
    )
    cache = memory_store()
    cascade = make_cascade(records, cache=cache)
    verdicts = fetch_stage3_verdicts(rows, cascade, model_version="v")

    # LLM mock always says KERN: right for even rows (KERN), wrong for odd
    val_labels = [r.label for r in rows]
    llm_only_f1 = float(
        f1_score(
            val_labels, ["KERN"] * len(val_labels), average="macro", zero_division=0
        )
    )

    result = sweep_thresholds(
        rows,
        verdicts,
        llm_only_val_macro_f1=llm_only_f1,
        tau1_values=[0.1, 0.99],
        tau2_values=[0.99],
    )
    assert len(result.points) == 2
    # tau1=0.1 accepts stage 1 on every row -> zero LLM cost
    cheap = next(p for p in result.points if p.tau1 == 0.1)
    assert cheap.llm_calls_per_1000 == pytest.approx(0.0)
    assert cheap.cost_per_1000_usd == pytest.approx(0.0)
    assert cheap.stage_shares == {"baseline": 1.0}
    # tau1=0.99 sends unsure rows to stage 3 -> llm share > 0
    pricey = next(p for p in result.points if p.tau1 == 0.99)
    assert pricey.stage_shares.get("llm", 0) > 0
    # selection prefers the cheap point (both within tolerance of the reference)
    assert result.selected is not None
    assert result.selected.tau1 == 0.1


@pytest.mark.unit
def test_select_raises_when_no_point_qualifies() -> None:
    rows = [
        RowStages(
            text=f"t{i}",
            label="KERN",
            template=f"t{i}",
            s1_label="KERN",
            s1_confidence=0.99,
            knn_label="KERN",
            vote_share=1.0,
        )
        for i in range(4)
    ]
    # all routing answers are wrong (label KERN vs prediction normal)
    wrong_rows = list(rows)
    for r in wrong_rows:
        object.__setattr__(r, "s1_label", "normal")
        object.__setattr__(r, "knn_label", "normal")
    verdicts: dict[int, Any] = {}
    result = sweep_thresholds(
        wrong_rows,
        verdicts,
        llm_only_val_macro_f1=1.0,
        tau1_values=[0.9],
        tau2_values=[0.8],
    )
    assert result.selected is None
    assert result.selection_error is not None
    assert "no (tau1, tau2)" in result.selection_error
    with pytest.raises(ValueError, match=r"no \(tau1, tau2\) point"):
        select_thresholds(result.points, llm_only_val_macro_f1=1.0)


@pytest.mark.unit
def test_select_tie_breaks_on_higher_f1_then_lower_tau() -> None:
    def point(tau1: float, f1: float, cost: float) -> SweepPoint:
        return SweepPoint(
            tau1=tau1,
            tau2=0.8,
            n_rows=10,
            macro_f1=f1,
            stage_shares={"baseline": 1.0},
            llm_calls_per_1000=0.0,
            cost_per_1000_usd=cost,
            cache_hit_rate=0.0,
        )

    # equal cost: higher F1 wins
    chosen = select_thresholds(
        [point(0.9, 0.80, 0.0), point(0.8, 0.85, 0.0)],
        llm_only_val_macro_f1=0.90,
        tolerance=0.10,
    )
    assert chosen.macro_f1 == pytest.approx(0.85)
    # equal cost and F1: lower tau1 wins
    chosen = select_thresholds(
        [point(0.9, 0.85, 0.0), point(0.8, 0.85, 0.0)],
        llm_only_val_macro_f1=0.90,
        tolerance=0.10,
    )
    assert chosen.tau1 == 0.8


@pytest.mark.unit
def test_sweep_rejects_bad_input() -> None:
    rows = [RowStages("t", "KERN", "t", "KERN", 0.99, "KERN", 1.0)]
    with pytest.raises(ValueError, match="no validation rows"):
        sweep_thresholds([], {}, 1.0, [0.9], [0.8])
    with pytest.raises(ValueError, match="non-empty"):
        sweep_thresholds(rows, {}, 1.0, [], [0.8])
    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        sweep_thresholds(rows, {}, 1.0, [1.5], [0.8])


@pytest.mark.unit
def test_llm_only_reference_measured_on_validation() -> None:
    records = make_records(40)
    split = make_split(40)
    llm = LlmClient(
        settings=LlmSettings(model="stub"),
        transport=_MockTransport("KERN"),
        classes=["normal", "KERN"],
    )
    value = llm_only_val_macro_f1(records, split, llm)
    expected = float(
        f1_score(
            [records[i].label for i in split.val],
            ["KERN"] * len(split.val),
            average="macro",
            zero_division=0,
        )
    )
    assert value == pytest.approx(expected)


@pytest.mark.unit
def test_sweep_result_serializes() -> None:
    rows = [RowStages("t", "KERN", "t", "KERN", 0.99, "KERN", 1.0)]
    result = sweep_thresholds(
        rows, {}, llm_only_val_macro_f1=0.9, tau1_values=[0.9], tau2_values=[0.8]
    )
    payload = json.loads(json.dumps(result.to_dict()))
    assert payload["split"] == "validation"
    assert len(payload["points"]) == 1
    assert payload["points"][0]["tau1"] == 0.9
    # the cost-vs-F1 frontier is derived from the same points
    assert payload["cost_f1_frontier"] == payload["points"]


@pytest.mark.unit
def test_pareto_frontier_keeps_cost_f1_tradeoff() -> None:
    def point(tau1: float, f1: float, cost: float) -> SweepPoint:
        return SweepPoint(
            tau1=tau1,
            tau2=0.8,
            n_rows=10,
            macro_f1=f1,
            stage_shares={"baseline": 1.0},
            llm_calls_per_1000=cost * 1000,
            cost_per_1000_usd=cost,
            cache_hit_rate=0.0,
        )

    points = [
        point(0.1, 0.80, 0.0),  # on frontier: cheapest
        point(0.3, 0.75, 0.01),  # dominated: costs more, F1 lower than 0.80
        point(0.5, 0.90, 0.01),  # on frontier: same cost, higher F1
        point(0.7, 0.90, 0.05),  # dominated: equal F1, higher cost
        point(0.9, 0.95, 0.10),  # on frontier
    ]
    frontier = pareto_frontier(points)
    assert [(p.tau1, p.macro_f1) for p in frontier] == [
        (0.1, 0.80),
        (0.5, 0.90),
        (0.9, 0.95),
    ]
    # empty and single inputs
    assert pareto_frontier([]) == []
    assert len(pareto_frontier([point(0.9, 0.9, 0.5)])) == 1
    # equal-cost duplicates keep only the highest-F1 representative
    dup = pareto_frontier([point(0.5, 0.90, 0.01), point(0.3, 0.75, 0.01)])
    assert [p.tau1 for p in dup] == [0.5]
