"""Validation-only threshold sweep for tau1/tau2 (plan step 16).

Rules honoured here:

- ALL sweep evaluation happens on the VALIDATION split. The held-out test
  split is never touched by this module, so choosing tau1/tau2 can never
  tune on test (acceptance rule).
- The stage-1 probabilities and stage-2 kNN votes are computed ONCE per
  validation row; each (tau1, tau2) point is then pure routing arithmetic.
- Stage-3 verdicts are fetched once for the maximal fall-through set
  (tau1 = tau2 = 1.0) with the cache attached, so the LLM is called at most
  once per distinct (template, params) across the whole sweep. The per-point
  LLM calls/cost count only FRESH calls (rows whose verdict was not a cache
  hit), which is the honest steady-state cost of that threshold pair.
- Selection: the cheapest point (lowest cost per 1,000 lines) whose
  validation macro-F1 is within ``tolerance`` of the LLM-only validation
  macro-F1 (spec target: within 2 F1 points). Ties break on higher F1, then
  on lower tau1/tau2 for determinism. If no point qualifies, selection
  raises instead of silently returning a worse point.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from ml.cascade import Cascade, Stage1Model
from ml.embeddings import Encoder, KnnIndex
from ml.templates import template_of

# Maximal fall-through thresholds: every row that could ever reach stage 3
# at any legal (tau1, tau2) reaches it here, so one pass fetches all verdicts.
MAX_TAU = 1.0
DEFAULT_TOLERANCE = 0.02


@dataclass(frozen=True)
class RowStages:
    """Stage-1 and stage-2 outputs for one validation row (computed once)."""

    text: str
    label: str
    template: str
    s1_label: str
    s1_confidence: float
    knn_label: str
    vote_share: float


@dataclass(frozen=True)
class Stage3Verdict:
    """Cached-or-fresh stage-3 outcome for one row at the maximal fall-through."""

    label: str
    confidence: float
    cost_usd: float
    llm_calls: int
    cached: bool
    low_confidence: bool


@dataclass(frozen=True)
class SweepPoint:
    """One (tau1, tau2) candidate measured on the validation split."""

    tau1: float
    tau2: float
    n_rows: int
    macro_f1: float
    stage_shares: dict[str, float]
    llm_calls_per_1000: float
    cost_per_1000_usd: float
    cache_hit_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "tau1": self.tau1,
            "tau2": self.tau2,
            "n_rows": self.n_rows,
            "macro_f1": round(self.macro_f1, 4),
            "stage_shares": {k: round(v, 4) for k, v in self.stage_shares.items()},
            "llm_calls_per_1000": round(self.llm_calls_per_1000, 2),
            "cost_per_1000_usd": round(self.cost_per_1000_usd, 6),
            "cache_hit_rate": round(self.cache_hit_rate, 4),
        }


@dataclass
class SweepResult:
    """Full sweep output plus the selected operating point."""

    points: list[SweepPoint]
    llm_only_val_macro_f1: float
    tolerance: float
    selected: SweepPoint | None = None
    selection_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "split": "validation",
            "llm_only_val_macro_f1": round(self.llm_only_val_macro_f1, 4),
            "tolerance": self.tolerance,
            "n_points": len(self.points),
            "points": [p.to_dict() for p in self.points],
            # cost-vs-F1 frontier for the README chart: derived from the
            # measured points above, no new numbers
            "cost_f1_frontier": [p.to_dict() for p in pareto_frontier(self.points)],
        }
        if self.selected is not None:
            payload["selected"] = self.selected.to_dict()
        if self.selection_error is not None:
            payload["selection_error"] = self.selection_error
        return payload


def collect_val_stages(
    records: list[Any],
    split: Any,
    stage1: Stage1Model,
    encoder: Encoder,
    knn: KnnIndex,
    k: int,
) -> list[RowStages]:
    """Stage-1 probs + stage-2 votes for every VALIDATION row, computed once."""
    rows: list[RowStages] = []
    val_texts = [records[i].text for i in split.val]
    vectors = encoder.encode(val_texts)
    for row_idx, i in enumerate(split.val):
        record = records[i]
        s1 = stage1.predict_proba_one(record.text)
        prediction = knn.predict(np.asarray(vectors[row_idx], dtype="float32"), k=k)
        rows.append(
            RowStages(
                text=record.text,
                label=record.label,
                template=template_of(record.text),
                s1_label=s1.label,
                s1_confidence=s1.confidence,
                knn_label=prediction.label,
                vote_share=prediction.vote_share,
            )
        )
    return rows


def fetch_stage3_verdicts(
    rows: list[RowStages],
    cascade: Cascade,
    model_version: str,
) -> dict[int, Stage3Verdict]:
    """Stage-3 verdicts for the maximal fall-through set (tau1 = tau2 = 1.0).

    The cascade's cache store must be attached; verdicts that repeat a
    (template, params) key cost zero fresh LLM calls, and the ``cached``
    flag records which ones were hits so per-point cost stays honest.
    """
    verdicts: dict[int, Stage3Verdict] = {}
    for idx, row in enumerate(rows):
        if row.s1_confidence >= MAX_TAU or row.vote_share >= MAX_TAU:
            continue  # this row can never fall through to stage 3
        decision = cascade.classify(
            row.text, template_id=row.template, params={}, model_version=model_version
        )
        verdicts[idx] = Stage3Verdict(
            label=decision.label,
            confidence=decision.confidence,
            cost_usd=decision.cost_usd,
            llm_calls=decision.llm_calls,
            cached=decision.cached,
            low_confidence=decision.low_confidence,
        )
    return verdicts


def route_row(
    row: RowStages,
    tau1: float,
    tau2: float,
    verdict: Stage3Verdict | None,
) -> tuple[str, str]:
    """Same routing decisions as Cascade.classify, from precomputed stages.

    Returns (label, stage). ``verdict`` is None only when the row cannot
    reach stage 3 at any threshold; that is asserted, not assumed.
    """
    if row.s1_confidence >= tau1:
        return row.s1_label, "baseline"
    if row.vote_share >= tau2:
        return row.knn_label, "embedding"
    if verdict is None:
        raise ValueError(
            f"row {row.text[:40]!r} falls through to stage 3 but has no verdict"
        )
    if verdict.low_confidence:
        # stage-3 fallback keeps the deterministic stage-1 answer
        return row.s1_label, "baseline"
    return verdict.label, "llm"


def pareto_frontier(points: list["SweepPoint"]) -> list["SweepPoint"]:
    """Cost-vs-F1 Pareto frontier over the measured sweep points.

    A point is on the frontier when no other point is both cheaper or equal
    in cost AND better or equal in macro-F1 (with at least one strict
    inequality). Deterministic: sorted by (cost, -F1, tau1, tau2); equal-cost
    duplicates keep only the highest-F1 representative. Pure arithmetic over
    measured points — no new numbers are produced here.
    """
    if not points:
        return []
    best_per_cost: dict[float, SweepPoint] = {}
    for p in points:
        cur = best_per_cost.get(p.cost_per_1000_usd)
        if cur is None or (p.macro_f1, -p.tau1, -p.tau2) > (
            cur.macro_f1,
            -cur.tau1,
            -cur.tau2,
        ):
            best_per_cost[p.cost_per_1000_usd] = p
    frontier: list[SweepPoint] = []
    best_f1 = -1.0
    for cost in sorted(best_per_cost):
        p = best_per_cost[cost]
        if p.macro_f1 > best_f1:
            frontier.append(p)
            best_f1 = p.macro_f1
    return frontier


def sweep_thresholds(
    rows: list[RowStages],
    verdicts: dict[int, Stage3Verdict],
    llm_only_val_macro_f1: float,
    tau1_values: list[float],
    tau2_values: list[float],
    tolerance: float = DEFAULT_TOLERANCE,
) -> SweepResult:
    """Evaluate every (tau1, tau2) pair on validation and select the point."""
    if not rows:
        raise ValueError("no validation rows to sweep")
    if not tau1_values or not tau2_values:
        raise ValueError("tau1_values and tau2_values must both be non-empty")
    for tau in [*tau1_values, *tau2_values]:
        if not 0.0 <= tau <= 1.0:
            raise ValueError(f"tau values must be in [0, 1], got {tau}")

    points: list[SweepPoint] = []
    for tau1 in tau1_values:
        for tau2 in tau2_values:
            points.append(_evaluate_point(rows, verdicts, tau1, tau2))

    result = SweepResult(
        points=points,
        llm_only_val_macro_f1=llm_only_val_macro_f1,
        tolerance=tolerance,
    )
    try:
        result.selected = select_thresholds(points, llm_only_val_macro_f1, tolerance)
    except ValueError as exc:
        result.selection_error = str(exc)
    return result


def _evaluate_point(
    rows: list[RowStages],
    verdicts: dict[int, Stage3Verdict],
    tau1: float,
    tau2: float,
) -> SweepPoint:
    labels: list[str] = []
    preds: list[str] = []
    stages: list[str] = []
    fresh_calls = 0
    fresh_cost = 0.0
    cache_hits = 0
    for idx, row in enumerate(rows):
        verdict = verdicts.get(idx)
        if verdict is not None and verdict.cached:
            cache_hits += 1
        label, stage = route_row(row, tau1, tau2, verdict)
        labels.append(row.label)
        preds.append(label)
        stages.append(stage)
        # only rows that actually reach stage 3 at THIS point can cost money,
        # and only fresh (non-cached) verdicts are real calls
        if stage == "llm" and verdict is not None and not verdict.cached:
            fresh_calls += verdict.llm_calls
            fresh_cost += verdict.cost_usd

    counts: dict[str, int] = {}
    for stage in stages:
        counts[stage] = counts.get(stage, 0) + 1
    shares = {s: counts[s] / len(stages) for s in sorted(counts)}
    n = len(rows)
    return SweepPoint(
        tau1=tau1,
        tau2=tau2,
        n_rows=n,
        macro_f1=float(f1_score(labels, preds, average="macro", zero_division=0)),
        stage_shares=shares,
        llm_calls_per_1000=fresh_calls * 1000.0 / n,
        cost_per_1000_usd=fresh_cost * 1000.0 / n,
        cache_hit_rate=cache_hits / n,
    )


def select_thresholds(
    points: list[SweepPoint],
    llm_only_val_macro_f1: float,
    tolerance: float = DEFAULT_TOLERANCE,
) -> SweepPoint:
    """Cheapest point within ``tolerance`` F1 of LLM-only (on validation).

    No qualifying point raises: callers must see the failure rather than get
    a threshold pair that silently misses the quality target.
    """
    if not points:
        raise ValueError("no sweep points to select from")
    floor = llm_only_val_macro_f1 - tolerance
    qualifying = [p for p in points if p.macro_f1 >= floor]
    if not qualifying:
        best = max(points, key=lambda p: p.macro_f1)
        raise ValueError(
            f"no (tau1, tau2) point reaches macro-F1 {floor:.4f} on validation; "
            f"best point tau1={best.tau1} tau2={best.tau2} "
            f"macro_f1={best.macro_f1:.4f}"
        )
    return min(
        qualifying,
        key=lambda p: (
            p.cost_per_1000_usd,
            -p.macro_f1,
            p.tau1,
            p.tau2,
        ),
    )


def llm_only_val_macro_f1(
    records: list[Any],
    split: Any,
    llm: Any,
    fallback_label: str = "normal",
) -> float:
    """LLM-only macro-F1 on the VALIDATION split (the selection reference).

    Same fallback rule as the eval command: a failed/unavailable provider
    yields ``fallback_label`` so the reference score is always measurable.
    """
    labels: list[str] = []
    preds: list[str] = []
    for i in split.val:
        text = records[i].text
        result = llm.classify(text, fallback_label=fallback_label)
        labels.append(records[i].label)
        preds.append(result.label)
    if not labels:
        raise ValueError("no validation rows for the LLM-only reference")
    return float(f1_score(labels, preds, average="macro", zero_division=0))
