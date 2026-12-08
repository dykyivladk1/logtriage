"""Tests for the index builder: train-only enforcement and metadata."""

import json

import pytest

from ml.build_index import build_knn_index
from ml.embeddings import DeterministicEncoder, load_index


def test_build_index_from_train_rows(tmp_path) -> None:
    enc = DeterministicEncoder(dim=16)
    texts = ["alpha rotate", "alpha rotate", "beta fail"]
    labels = ["APP", "APP", "KERN"]
    index = build_knn_index(enc, texts, labels)
    assert len(index) == 3
    q = enc.encode(["alpha rotate"])[0]
    assert index.predict(q, k=3).label == "APP"


def test_build_index_rejects_empty_and_mismatched() -> None:
    enc = DeterministicEncoder(dim=16)
    with pytest.raises(ValueError):
        build_knn_index(enc, [], [])
    with pytest.raises(ValueError):
        build_knn_index(enc, ["a"], ["a", "b"])


def test_saved_index_records_train_only_provenance(tmp_path) -> None:
    enc = DeterministicEncoder(dim=16)
    index = build_knn_index(enc, ["x one", "y two"], ["APP", "KERN"])
    from ml.embeddings import index_version, save_index

    version = index_version(b"abc", enc.name, index.labels, len(index))
    path = save_index(
        index,
        tmp_path,
        enc.name,
        version,
        {"n_train": len(index), "split": "train-only"},
    )
    _, metadata = load_index(path)
    assert metadata["split"] == "train-only"
    assert metadata["n_train"] == 2
    assert metadata["label_classes"] == ["APP", "KERN"]
    json.loads(path.with_suffix(".json").read_text())
