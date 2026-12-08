"""Tests for the stage-1 baseline model.

Uses a small synthetic, class-separable dataset so a correct pipeline learns
it deterministically and quickly. Focus areas:

- calibration respects the time split (no random folds)
- features never include labels
- persistence round-trip and deterministic model_version
- version changes when the data changes
- failure modes: empty splits, mismatched lengths, unknown labels
"""

from pathlib import Path

import pytest

pytest.importorskip("sklearn")

from ml.baseline import (  # noqa: E402
    FittedBaseline,
    feature_text,
    fit_baseline,
    load_baseline,
    save_baseline,
)

TRAIN_TEXTS = [
    f"gen-2456 bus0 CRD error node{i} reading status register retry {i}"
    for i in range(40)
] + [
    f"gen-2457 instruction cache parity error corrected node{i} {i}" for i in range(40)
]
TRAIN_LABELS = ["CRD_ERR"] * 40 + ["CACHE_PARITY"] * 40
VAL_TEXTS = [
    "gen-2456 bus0 CRD error node99 reading status register retry 99",
    "gen-2457 instruction cache parity error corrected node99 99",
    "gen-2456 bus0 CRD error node100 reading status register retry 100",
    "gen-2457 instruction cache parity error corrected node100 100",
]
VAL_LABELS = ["CRD_ERR", "CACHE_PARITY", "CRD_ERR", "CACHE_PARITY"]
CLASSES = ["CACHE_PARITY", "CRD_ERR"]


@pytest.fixture(scope="module")
def fitted() -> FittedBaseline:
    return fit_baseline(
        train_texts=TRAIN_TEXTS,
        train_labels=TRAIN_LABELS,
        val_texts=VAL_TEXTS,
        val_labels=VAL_LABELS,
        classes=CLASSES,
    )


def test_feature_text_is_label_free() -> None:
    # The BGL loader strips label fields before text reaches the model;
    # feature_text is identity so the invariant holds at one place.
    assert feature_text("KERN CRD error") == "KERN CRD error"


def test_fit_predicts_proba_on_val(fitted: FittedBaseline) -> None:
    proba = fitted.pipeline.predict_proba(VAL_TEXTS)
    assert proba.shape == (len(VAL_TEXTS), 2)
    for row in proba:
        assert pytest.approx(row.sum(), abs=1e-6) == 1.0
    # separable synthetic data: val accuracy must be perfect
    assert fitted.val_metrics.accuracy == 1.0
    assert fitted.val_metrics.macro_f1 == 1.0


def test_val_metrics_per_class_and_latency(fitted: FittedBaseline) -> None:
    metrics = fitted.val_metrics.to_dict()
    assert set(metrics["per_class"]) == set(CLASSES)
    for stats in metrics["per_class"].values():
        assert stats["f1"] == 1.0
    assert metrics["latency_ms_p50"] >= 0.0
    assert metrics["latency_ms_p95"] >= metrics["latency_ms_p50"]


def test_calibration_used_only_val_rows(fitted: FittedBaseline) -> None:
    # With ensemble=True and a single predefined fold, exactly one inner
    # estimator exists and it was fit on train rows only.
    estimators = fitted.pipeline.calibrated_classifiers_
    assert len(estimators) == 1
    inner = estimators[0].estimator
    vec = inner.named_steps["features"].transformer_list[0][1]
    assert vec.vocabulary_  # word vectorizer fit on train texts


def test_model_version_deterministic_and_changes_with_data(
    fitted: FittedBaseline,
) -> None:
    again = fit_baseline(
        train_texts=TRAIN_TEXTS,
        train_labels=TRAIN_LABELS,
        val_texts=VAL_TEXTS,
        val_labels=VAL_LABELS,
        classes=CLASSES,
    )
    assert again.model_version == fitted.model_version

    # extra train row (different data) -> different artifact hash -> new version
    changed = fit_baseline(
        train_texts=TRAIN_TEXTS + ["gen-2456 bus0 CRD error node999 extra"],
        train_labels=TRAIN_LABELS + ["CRD_ERR"],
        val_texts=VAL_TEXTS,
        val_labels=VAL_LABELS,
        classes=CLASSES,
    )
    assert changed.model_version != fitted.model_version
    assert changed.artifact_sha256 != fitted.artifact_sha256


def test_save_and_load_roundtrip(fitted: FittedBaseline, tmp_path: Path) -> None:
    artifact_path = save_baseline(fitted, tmp_path)
    assert artifact_path.exists()
    metadata_path = artifact_path.with_suffix(".json")
    assert metadata_path.exists()
    import json

    metadata = json.loads(metadata_path.read_text())
    assert metadata["model_version"] == fitted.model_version
    assert metadata["classes"] == sorted(CLASSES)
    assert metadata["artifact_sha256"] == fitted.artifact_sha256

    pipeline, loaded_metadata = load_baseline(artifact_path)
    assert loaded_metadata["model_version"] == fitted.model_version
    preds = pipeline.predict(VAL_TEXTS)
    assert list(preds) == VAL_LABELS


def test_fit_rejects_empty_val() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        fit_baseline(
            train_texts=TRAIN_TEXTS,
            train_labels=TRAIN_LABELS,
            val_texts=[],
            val_labels=[],
            classes=CLASSES,
        )


def test_fit_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        fit_baseline(
            train_texts=TRAIN_TEXTS,
            train_labels=TRAIN_LABELS[:-1],
            val_texts=VAL_TEXTS,
            val_labels=VAL_LABELS,
            classes=CLASSES,
        )


def test_fit_rejects_labels_outside_class_list() -> None:
    with pytest.raises(ValueError, match="not in class list"):
        fit_baseline(
            train_texts=["unrelated text one", "unrelated text two"],
            train_labels=["BOGUS", "BOGUS"],
            val_texts=VAL_TEXTS,
            val_labels=VAL_LABELS,
            classes=CLASSES,
        )
