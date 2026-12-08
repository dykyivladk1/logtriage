"""Stage-1 baseline model: TF-IDF (word + char n-grams) -> balanced logistic
regression, wrapped in a calibration layer.

Design points that the spec demands:

- Features come from ``BglRecord.text`` only, which the loader builds AFTER
  the alert-category and kind fields, so the label cannot leak into features.
- Calibration must respect time splits: the base estimator is fit on the
  train split and calibrated on the validation split (a single fold given by
  ``PredefinedSplit``), never on random folds that would mix future rows into
  the fit.
- Threshold tuning (tau_1) happens in the later threshold sweep on the
  validation set; this module only produces calibrated probabilities.

The artifact is persisted with joblib and versioned by the SHA-256 of its
serialized bytes plus its metadata, so the same data and parameters always
produce the same model_version.
"""

import hashlib
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.pipeline import FeatureUnion, Pipeline

# Vectorizer settings: word and char n-grams over the (label-stripped) text.
WORD_PARAMS: dict[str, Any] = {
    "analyzer": "word",
    "ngram_range": (1, 2),
    "min_df": 1,
    "sublinear_tf": True,
}
CHAR_PARAMS: dict[str, Any] = {
    "analyzer": "char_wb",
    "ngram_range": (2, 5),
    "min_df": 1,
    "sublinear_tf": True,
}


def feature_text(text: str) -> str:
    """Model input for one line.

    Kept as a function so there is exactly one place where features are
    assembled; it must never see the label. Callers pass BglRecord.text,
    which the BGL loader already stripped of label fields.
    """
    return text


def build_pipeline() -> Pipeline:
    """Uncalibrated baseline pipeline (used as the base estimator)."""
    return Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        ("word", TfidfVectorizer(**WORD_PARAMS)),
                        ("char", TfidfVectorizer(**CHAR_PARAMS)),
                    ]
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    C=1.0,
                ),
            ),
        ]
    )


@dataclass(frozen=True)
class ValMetrics:
    """Metrics measured on the validation split only (never test)."""

    n_val: int
    accuracy: float
    macro_f1: float
    per_class: dict[str, dict[str, float]]
    latency_ms_p50: float
    latency_ms_p95: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_val": self.n_val,
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "per_class": self.per_class,
            "latency_ms_p50": self.latency_ms_p50,
            "latency_ms_p95": self.latency_ms_p95,
        }


@dataclass
class FittedBaseline:
    """A trained stage-1 model plus provenance metadata."""

    pipeline: CalibratedClassifierCV
    model_version: str
    classes: list[str]
    n_train: int
    n_val: int
    val_metrics: ValMetrics
    artifact_sha256: str


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values), q))


def evaluate_on_val(
    pipeline: CalibratedClassifierCV, texts: list[str], labels: list[str]
) -> ValMetrics:
    """Measure accuracy/macro-F1 and single-line predict latency on val data."""
    if not texts:
        raise ValueError("no validation rows to evaluate")
    latencies: list[float] = []
    preds: list[str] = []
    for text in texts:
        start = time.perf_counter()
        preds.append(str(pipeline.predict([text])[0]))
        latencies.append((time.perf_counter() - start) * 1000.0)
    accuracy = float(accuracy_score(labels, preds))
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    prec, rec, f1, _ = precision_recall_fscore_support(
        labels, preds, zero_division=0, labels=sorted(set(labels) | set(preds))
    )
    per_class = {
        cls: {
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
        }
        for cls, p, r, f in zip(
            sorted(set(labels) | set(preds)), prec, rec, f1, strict=True
        )
    }
    return ValMetrics(
        n_val=len(texts),
        accuracy=accuracy,
        macro_f1=macro_f1,
        per_class=per_class,
        latency_ms_p50=_percentile(latencies, 50),
        latency_ms_p95=_percentile(latencies, 95),
    )


def fit_baseline(
    train_texts: Sequence[str],
    train_labels: Sequence[str],
    val_texts: Sequence[str],
    val_labels: Sequence[str],
    classes: Sequence[str],
) -> FittedBaseline:
    """Fit the base estimator on train and calibrate on validation.

    ``PredefinedSplit`` marks every train row as -1 (never a test fold) and
    every validation row as fold 0, so CalibratedClassifierCV refits the base
    estimator on train only and computes calibration on the later-in-time
    validation rows. Random CV would leak future rows into the fit.
    """
    if not train_texts or not val_texts:
        raise ValueError("train and validation splits must both be non-empty")
    if len(train_texts) != len(train_labels) or len(val_texts) != len(val_labels):
        raise ValueError("text/label length mismatch")
    unknown = set(train_labels) | set(val_labels)
    missing = unknown - set(classes)
    if missing:
        raise ValueError(f"labels not in class list: {sorted(missing)}")

    fold_assignments = np.concatenate(
        [np.full(len(train_texts), -1), np.zeros(len(val_texts), dtype=int)]
    )
    from sklearn.model_selection import PredefinedSplit

    # ensemble=True with a single predefined fold keeps exactly one fitted
    # estimator: fit on the train rows only, probabilities calibrated on the
    # validation rows. (ensemble=False would refit on ALL rows, which would
    # leak validation data into the final model.)
    calibrated = CalibratedClassifierCV(
        estimator=build_pipeline(),
        method="sigmoid",
        cv=PredefinedSplit(fold_assignments),
        ensemble=True,
    )
    all_texts = list(train_texts) + list(val_texts)
    all_labels = list(train_labels) + list(val_labels)
    calibrated.fit(all_texts, all_labels)

    val_metrics = evaluate_on_val(calibrated, list(val_texts), list(val_labels))
    import io

    buf = io.BytesIO()
    joblib.dump(calibrated, buf, compress=3)
    digest = hashlib.sha256(buf.getvalue()).hexdigest()
    version_payload = json.dumps(
        {
            "kind": "baseline-tfidf-lr-v1",
            "artifact_sha256": digest,
            "classes": sorted(classes),
            "n_train": len(train_texts),
            "n_val": len(val_texts),
            "word_params": WORD_PARAMS,
            "char_params": CHAR_PARAMS,
        },
        sort_keys=True,
    )
    model_version = hashlib.sha256(version_payload.encode()).hexdigest()[:16]
    return FittedBaseline(
        pipeline=calibrated,
        model_version=model_version,
        classes=sorted(classes),
        n_train=len(train_texts),
        n_val=len(val_texts),
        val_metrics=val_metrics,
        artifact_sha256=digest,
    )


def save_baseline(fitted: FittedBaseline, model_dir: str | Path) -> Path:
    """Persist artifact + metadata; returns the artifact path."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = model_dir / f"baseline-{fitted.model_version}.joblib"
    joblib.dump(fitted.pipeline, artifact_path, compress=3)
    metadata = {
        "model_version": fitted.model_version,
        "kind": "baseline-tfidf-lr-v1",
        "classes": fitted.classes,
        "n_train": fitted.n_train,
        "n_val": fitted.n_val,
        "artifact_sha256": fitted.artifact_sha256,
        "val_metrics": fitted.val_metrics.to_dict(),
    }
    (model_dir / f"baseline-{fitted.model_version}.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    return artifact_path


def load_baseline(
    artifact_path: str | Path,
) -> tuple[CalibratedClassifierCV, dict[str, Any]]:
    """Load a saved model and its metadata json (sitting next to it)."""
    artifact_path = Path(artifact_path)
    pipeline = joblib.load(artifact_path)
    metadata_path = artifact_path.with_suffix(".json")
    metadata: dict[str, Any] = json.loads(metadata_path.read_text())
    return pipeline, metadata
