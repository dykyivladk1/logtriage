"""Evaluation command: four approaches on the same eligible subset.

What this module guarantees (spec, "Eval report" + acceptance rules):

- Baseline-only, embeddings-only, LLM-only and the cascade classify the
  EXACT same rows, so quality comparisons are never apples-to-oranges.
- Default eligible subset is the golden set (fixed seed, stratified sample
  of the test split) because LLM-only on the full test set costs money;
  ``--subset full_test`` switches to all test rows.
- Cheap models (baseline, embeddings) are additionally evaluated on the
  FULL test split; those numbers are stored under ``full_test_cheap`` and
  are never mixed into the headline comparison.
- Latency is measured per line with a monotonic clock; LLM calls and cost
  are summed from the clients' own accounting and scaled per 1,000 lines.
  Cost comes from the transport/stub accounting (currently 0.0 unless a
  transport reports it) — nothing is invented here.
- Templates seen in train are tracked so every approach also reports
  metrics on unseen templates only (leakage honesty).
- With ``--sweep`` the tau1/tau2 sweep runs on the VALIDATION split only
  (ml/tune_thresholds); the held-out test is never used for selection.
- With ``--report-dir`` a markdown report (reports/eval.md) is rendered
  from the same payload as eval.json via ml/report.

The LLM is always injected: the CLI requires either a real API key in the
environment or ``--mock-llm`` (a deterministic stub flagged in the report,
useful only for plumbing smoke runs, never for quality numbers). Unit tests
use the same mock transport — no network in tests.
"""

import argparse
import json
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support

from ml.cache_budget import Budget
from ml.cascade import Cascade, SklearnStage1
from ml.embeddings import Encoder, KnnIndex
from ml.llm import LlmClient, LlmSettings
from ml.splits import Split
from ml.templates import template_of

# Fallback used by the LLM-only approach when the provider fails. It is a
# constant on purpose: LLM-only has no stage-1 model, and a failed call must
# still yield a label so the row set stays identical across approaches.
LLM_ONLY_FALLBACK_LABEL = "normal"
MOCK_LLM_CONFIDENCE = 0.9

# tau sweep grid for --sweep (validation only)
SWEEP_TAU1_VALUES = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
SWEEP_TAU2_VALUES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
SWEEP_TOLERANCE = 0.02


class MockTransport:
    """Deterministic stub transport: always answers the most common class.

    Quality numbers produced with this are meaningless; the report flags
    ``mock_llm: true`` so they can never be mistaken for real measurements.
    """

    def __init__(self, label: str = LLM_ONLY_FALLBACK_LABEL) -> None:
        self.label = label

    def complete_json(self, system: str, prompt: str) -> str:
        return json.dumps(
            {
                "label": self.label,
                "confidence": MOCK_LLM_CONFIDENCE,
                "reason": "mock transport answer (not a real measurement)",
            }
        )


@dataclass
class ApproachResult:
    """Metrics for one approach on one row set."""

    name: str
    n_rows: int
    macro_f1: float
    per_class: dict[str, dict[str, float]]
    confusion: dict[str, dict[str, int]]
    unseen_template_macro_f1: float
    unseen_template_n: int
    latency_ms_p50: float
    latency_ms_p95: float
    llm_calls_per_1000: float | None = None
    cost_per_1000_usd: float | None = None
    stage_shares: dict[str, float] | None = None
    cache_hits: int | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "n_rows": self.n_rows,
            "macro_f1": round(self.macro_f1, 4),
            "per_class": self.per_class,
            "confusion": self.confusion,
            "unseen_template": {
                "n_rows": self.unseen_template_n,
                "macro_f1": round(self.unseen_template_macro_f1, 4),
            },
            "latency_ms": {
                "p50": round(self.latency_ms_p50, 3),
                "p95": round(self.latency_ms_p95, 3),
            },
        }
        if self.llm_calls_per_1000 is not None:
            payload["llm_calls_per_1000"] = round(self.llm_calls_per_1000, 2)
        if self.cost_per_1000_usd is not None:
            payload["cost_per_1000_usd"] = round(self.cost_per_1000_usd, 6)
        if self.stage_shares is not None:
            payload["stage_shares"] = {
                k: round(v, 4) for k, v in self.stage_shares.items()
            }
        if self.cache_hits is not None:
            payload["cache_hits"] = self.cache_hits
        return payload


@dataclass
class EvalReport:
    """Full eval output: subset provenance plus the four approaches."""

    generated_at: str
    subset: str  # "golden" | "full_test"
    subset_size: int
    test_size: int
    mock_llm: bool
    config: dict[str, Any]
    approaches: dict[str, ApproachResult]
    full_test_cheap: dict[str, ApproachResult] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "subset": self.subset,
            "subset_size": self.subset_size,
            "test_size": self.test_size,
            "mock_llm": self.mock_llm,
            "config": self.config,
            "approaches": {k: v.to_dict() for k, v in self.approaches.items()},
            "full_test_cheap": {
                k: v.to_dict() for k, v in self.full_test_cheap.items()
            },
        }


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values), q))


def _build_confusion(labels: list[str], preds: list[str]) -> dict[str, dict[str, int]]:
    classes = sorted(set(labels) | set(preds))
    matrix = {truth: dict.fromkeys(classes, 0) for truth in classes}
    for truth, pred in zip(labels, preds, strict=True):
        matrix[truth][pred] += 1
    return matrix


def metrics_for_rows(
    name: str,
    labels: list[str],
    preds: list[str],
    templates: list[str],
    train_templates: set[str],
    latencies_ms: list[float],
    llm_calls: list[int] | None = None,
    costs: list[float] | None = None,
    stages: list[str] | None = None,
    cache_hits: int | None = None,
) -> ApproachResult:
    """Compute the spec's metric set for one approach on one row set."""
    if not labels:
        raise ValueError(f"no rows to evaluate for approach {name!r}")
    present = sorted(set(labels) | set(preds))
    _prec, _rec, _f1, _ = precision_recall_fscore_support(
        labels, preds, zero_division=0, labels=present
    )
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    per_class = {
        cls: {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f), 4),
        }
        for cls, p, r, f in zip(present, _prec, _rec, _f1, strict=True)
    }

    # Unseen-template subset: same rows, only templates absent from train.
    unseen_idx = [i for i, t in enumerate(templates) if t not in train_templates]
    if unseen_idx:
        unseen_labels = [labels[i] for i in unseen_idx]
        unseen_preds = [preds[i] for i in unseen_idx]
        unseen_f1 = float(
            f1_score(unseen_labels, unseen_preds, average="macro", zero_division=0)
        )
    else:
        unseen_f1 = 0.0

    result = ApproachResult(
        name=name,
        n_rows=len(labels),
        macro_f1=macro_f1,
        per_class=per_class,
        confusion=_build_confusion(labels, preds),
        unseen_template_macro_f1=unseen_f1,
        unseen_template_n=len(unseen_idx),
        latency_ms_p50=_percentile(latencies_ms, 50),
        latency_ms_p95=_percentile(latencies_ms, 95),
        cache_hits=cache_hits,
    )
    if llm_calls is not None:
        result.llm_calls_per_1000 = sum(llm_calls) * 1000.0 / len(labels)
    if costs is not None:
        result.cost_per_1000_usd = sum(costs) * 1000.0 / len(labels)
    if stages is not None:
        counts = Counter(stages)
        result.stage_shares = {s: counts[s] / len(stages) for s in sorted(counts)}
    return result


def _eval_baseline(
    stage1: SklearnStage1, texts: list[str]
) -> tuple[list[str], list[float]]:
    preds: list[str] = []
    latencies: list[float] = []
    for text in texts:
        start = time.perf_counter()
        preds.append(stage1.predict_proba_one(text).label)
        latencies.append((time.perf_counter() - start) * 1000.0)
    return preds, latencies


def _eval_embeddings(
    encoder: Encoder, knn: KnnIndex, texts: list[str], k: int
) -> tuple[list[str], list[float]]:
    """Embeddings-only: batch encode, then vote per row."""
    start = time.perf_counter()
    vectors = encoder.encode(texts)
    encode_ms = (time.perf_counter() - start) * 1000.0
    per_row = encode_ms / max(len(texts), 1)
    preds: list[str] = []
    for i in range(len(texts)):
        prediction = knn.predict(np.asarray(vectors[i], dtype=np.float32), k=k)
        preds.append(prediction.label)
    return preds, [per_row] * len(texts)


def _eval_llm_only(
    llm: LlmClient, texts: list[str], budget: Budget | None
) -> tuple[list[str], list[float], list[int], list[float]]:
    preds: list[str] = []
    latencies: list[float] = []
    calls: list[int] = []
    costs: list[float] = []
    for text in texts:
        start = time.perf_counter()
        result = llm.classify(text, fallback_label=LLM_ONLY_FALLBACK_LABEL)
        latencies.append((time.perf_counter() - start) * 1000.0)
        preds.append(result.label)
        calls.append(result.llm_calls)
        costs.append(result.cost_usd)
        if budget is not None:
            budget.record(result.cost_usd, result.llm_calls)
    return preds, latencies, calls, costs


def _eval_cascade(
    cascade: Cascade, texts: list[str], model_version: str
) -> tuple[list[str], list[float], list[int], list[float], list[str], int]:
    preds: list[str] = []
    latencies: list[float] = []
    calls: list[int] = []
    costs: list[float] = []
    stages: list[str] = []
    cache_hits = 0
    for text in texts:
        template_id = template_of(text)
        start = time.perf_counter()
        decision = cascade.classify(
            text, template_id=template_id, params={}, model_version=model_version
        )
        latencies.append((time.perf_counter() - start) * 1000.0)
        preds.append(decision.label)
        calls.append(decision.llm_calls)
        costs.append(decision.cost_usd)
        stages.append(decision.stage)
        if decision.cached:
            cache_hits += 1
        if decision.cost_usd:
            cascade.budget.record(decision.cost_usd, decision.llm_calls)
    return preds, latencies, calls, costs, stages, cache_hits


def run_eval(
    records: list[Any],  # list[BglRecord]; kept untyped to avoid a cycle
    split: Split,
    stage1: SklearnStage1,
    encoder: Encoder,
    knn: KnnIndex,
    llm: LlmClient,
    budget: Budget | None = None,
    tau1: float = 0.9,
    tau2: float = 0.8,
    k: int = 10,
    cache_store: Any | None = None,
    subset: str = "golden",
    golden_indices: list[int] | None = None,
    model_version: str = "",
    mock_llm: bool = False,
    cascade: Cascade | None = None,
) -> EvalReport:
    """Evaluate the four approaches on identical rows.

    ``subset`` is "golden" (requires golden_indices, a subset of split.test)
    or "full_test". Cheap models additionally run on the full test split and
    land in ``full_test_cheap``, clearly separated from the headline subset.
    """
    if subset not in ("golden", "full_test"):
        raise ValueError("subset must be 'golden' or 'full_test'")
    if subset == "golden":
        if not golden_indices:
            raise ValueError("golden subset requires golden_indices")
        bad = set(golden_indices) - set(split.test)
        if bad:
            raise ValueError(
                f"golden indices outside the test split: {sorted(bad)[:5]}"
            )
        rows = list(golden_indices)
    else:
        rows = list(split.test)

    texts = [records[i].text for i in rows]
    labels = [records[i].label for i in rows]
    templates = [template_of(t) for t in texts]
    train_templates = {template_of(records[i].text) for i in split.train}

    approaches: dict[str, ApproachResult] = {}

    b_preds, b_lat = _eval_baseline(stage1, texts)
    approaches["baseline"] = metrics_for_rows(
        "baseline", labels, b_preds, templates, train_templates, b_lat
    )

    e_preds, e_lat = _eval_embeddings(encoder, knn, texts, k=k)
    approaches["embeddings"] = metrics_for_rows(
        "embeddings", labels, e_preds, templates, train_templates, e_lat
    )

    l_preds, l_lat, l_calls, l_costs = _eval_llm_only(llm, texts, budget)
    approaches["llm_only"] = metrics_for_rows(
        "llm_only",
        labels,
        l_preds,
        templates,
        train_templates,
        l_lat,
        llm_calls=l_calls,
        costs=l_costs,
    )

    if cascade is None:
        cascade = Cascade(
            stage1=stage1,
            knn=knn,
            encoder=encoder,
            llm=llm,
            budget=budget or Budget(),
            cache_store=cache_store,
            tau1=tau1,
            tau2=tau2,
            k=k,
        )
    c_preds, c_lat, c_calls, c_costs, c_stages, c_hits = _eval_cascade(
        cascade, texts, model_version
    )
    approaches["cascade"] = metrics_for_rows(
        "cascade",
        labels,
        c_preds,
        templates,
        train_templates,
        c_lat,
        llm_calls=c_calls,
        costs=c_costs,
        stages=c_stages,
        cache_hits=c_hits,
    )

    full_test_cheap: dict[str, ApproachResult] = {}
    if subset == "golden":
        test_texts = [records[i].text for i in split.test]
        test_labels = [records[i].label for i in split.test]
        test_templates = [template_of(t) for t in test_texts]
        ft_b_preds, ft_b_lat = _eval_baseline(stage1, test_texts)
        full_test_cheap["baseline"] = metrics_for_rows(
            "baseline",
            test_labels,
            ft_b_preds,
            test_templates,
            train_templates,
            ft_b_lat,
        )
        ft_e_preds, ft_e_lat = _eval_embeddings(encoder, knn, test_texts, k=k)
        full_test_cheap["embeddings"] = metrics_for_rows(
            "embeddings",
            test_labels,
            ft_e_preds,
            test_templates,
            train_templates,
            ft_e_lat,
        )

    return EvalReport(
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        subset=subset,
        subset_size=len(rows),
        test_size=len(split.test),
        mock_llm=mock_llm,
        config={"tau1": tau1, "tau2": tau2, "k": k, "model_version": model_version},
        approaches=approaches,
        full_test_cheap=full_test_cheap,
    )


def build_llm(
    mock: bool, settings: LlmSettings | None = None, classes: list[str] | None = None
) -> LlmClient:
    """Construct the stage-3 client for the eval job.

    ``mock=True`` wires the deterministic stub transport and is recorded in
    the report; without it, an empty API key raises before any rows run so a
    half-configured eval can never produce fake quality numbers.
    """
    resolved = settings or LlmSettings()
    if mock:
        return LlmClient(
            settings=resolved, transport=MockTransport(), classes=classes or []
        )
    if not resolved.api_key:
        raise RuntimeError(
            "LLM api_key is not set (LOGTRIAGE_LLM_API_KEY); pass --mock-llm "
            "for plumbing-only smoke runs or configure the provider"
        )
    return LlmClient(settings=resolved, classes=classes or [])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the four classification approaches"
    )
    parser.add_argument("file", help="path to a BGL log file (downloaded from Loghub)")
    parser.add_argument(
        "--model-dir", default="data/models", help="trained artifact directory"
    )
    parser.add_argument(
        "--classes", default="data/classes.json", help="class list json"
    )
    parser.add_argument("--subset", choices=("golden", "full_test"), default="golden")
    parser.add_argument(
        "--golden", default="data/golden.json", help="golden set indices json"
    )
    parser.add_argument("--out", default="reports/eval.json")
    parser.add_argument(
        "--report-dir",
        default=None,
        help="when set, also writes eval.md (markdown) into that directory",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="run the validation-only tau1/tau2 sweep and include it in the report",
    )
    parser.add_argument(
        "--encoder",
        choices=("minilm", "deterministic"),
        default="minilm",
        help="stage-2 encoder; deterministic is a hash stub for CI plumbing runs",
    )
    parser.add_argument("--tau1", type=float, default=0.9)
    parser.add_argument("--tau2", type=float, default=0.8)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument(
        "--mock-llm",
        action="store_true",
        help="deterministic stub transport (plumbing only)",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="disable the template cache (ablation)"
    )
    args = parser.parse_args(argv)

    from ml.baseline import load_baseline
    from ml.bgl import parse_bgl_file
    from ml.embeddings import load_index
    from ml.splits import time_split

    records = parse_bgl_file(args.file)
    if not records:
        parser.error(f"no parseable BGL lines in {args.file}")
    classes: list[str] = json.loads(Path(args.classes).read_text())

    artifacts = sorted(Path(args.model_dir).glob("baseline-*.joblib"))
    if not artifacts:
        parser.error(f"no baseline artifact in {args.model_dir}")
    pipeline, metadata = load_baseline(artifacts[-1])
    model_version = str(metadata["model_version"])

    knn_paths = sorted(Path(args.model_dir).glob("knn-*.npz"))
    if not knn_paths:
        parser.error(f"no kNN index in {args.model_dir}")
    knn, _knn_meta = load_index(knn_paths[-1])

    split = time_split(records)
    stage1 = SklearnStage1(pipeline, classes)
    llm = build_llm(mock=args.mock_llm, classes=classes)

    from ml.embeddings import MiniLMEncoder

    encoder: Encoder = MiniLMEncoder()
    golden: list[int] | None = None
    if args.subset == "golden":
        golden = json.loads(Path(args.golden).read_text())

    report = run_eval(
        records,
        split,
        stage1=stage1,
        encoder=encoder,
        knn=knn,
        llm=llm,
        tau1=args.tau1,
        tau2=args.tau2,
        k=args.k,
        cache_store=None if args.no_cache else _report_cache_store(),
        subset=args.subset,
        golden_indices=golden,
        model_version=model_version,
        mock_llm=args.mock_llm,
    )
    payload = report.to_dict()

    if args.sweep:
        payload["threshold_sweep"] = _run_sweep(
            records, split, stage1, encoder, knn, llm, model_version, args.k
        )

    if args.report_dir:
        from ml.report import build_provenance, write_reports

        knn_meta = json.loads(Path(knn_paths[-1]).with_suffix(".json").read_text())
        payload["provenance"] = build_provenance(
            Path(args.file),
            Path(args.classes),
            {
                "train": len(split.train),
                "val": len(split.val),
                "test": len(split.test),
            },
            {
                "baseline": model_version,
                "knn": str(knn_meta.get("model_version", "")),
                "llm": llm.settings.model,
            },
        )
        write_reports(payload, args.report_dir)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    summary = {
        name: round(result.macro_f1, 4) for name, result in report.approaches.items()
    }
    print(json.dumps({"subset": report.subset, "macro_f1": summary}))
    return 0


def _run_sweep(
    records: list[Any],
    split: Split,
    stage1: SklearnStage1,
    encoder: Encoder,
    knn: KnnIndex,
    llm: LlmClient,
    model_version: str,
    k: int,
) -> dict[str, Any]:
    """Validation-only tau sweep: LLM-only reference + sweep + selection."""
    from ml.tune_thresholds import (
        collect_val_stages,
        fetch_stage3_verdicts,
        llm_only_val_macro_f1,
        sweep_thresholds,
    )

    ref_f1 = llm_only_val_macro_f1(
        records, split, llm, fallback_label=LLM_ONLY_FALLBACK_LABEL
    )
    rows = collect_val_stages(records, split, stage1, encoder, knn, k=k)
    cascade = Cascade(
        stage1=stage1,
        knn=knn,
        encoder=encoder,
        llm=llm,
        budget=Budget(),
        cache_store=_report_cache_store(),
        tau1=1.0,
        tau2=1.0,
        k=k,
    )
    verdicts = fetch_stage3_verdicts(rows, cascade, model_version=model_version)
    result = sweep_thresholds(
        rows,
        verdicts,
        llm_only_val_macro_f1=ref_f1,
        tau1_values=SWEEP_TAU1_VALUES,
        tau2_values=SWEEP_TAU2_VALUES,
        tolerance=SWEEP_TOLERANCE,
    )
    return result.to_dict()


def _report_cache_store() -> Any:
    """In-memory cache for eval runs: the durable Postgres cache belongs to
    the worker; the eval measures the cascade logic, not the DB."""
    from ml.cache_budget import memory_store

    return memory_store()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
