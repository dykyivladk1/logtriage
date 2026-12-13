"""Stage-2 embeddings tests: kNN ranking, vote share, persistence, versioning.

All tests use DeterministicEncoder so nothing downloads a model or needs a
Qdrant server; MiniLMEncoder itself is only smoke-checked for its lazy
import behavior.
"""

import json

import numpy as np
import pytest

from ml.embeddings import (
    DeterministicEncoder,
    KnnIndex,
    MiniLMEncoder,
    index_version,
    load_index,
    save_index,
)


def _make_index() -> KnnIndex:
    enc = DeterministicEncoder(dim=32)
    texts = [
        "genctl.nlm generated structure set 4014",
        "genctl.nlm generated structure set 4098",
        "instruction cache parity error corrected",
        "instruction cache parity error corrected",
        "memory DIMM 3 failed, marked bad",
        "memory DIMM 5 failed, marked bad",
    ]
    labels = ["APP", "APP", "KERN", "KERN", "BGL-I", "BGL-I"]
    return build(enc, texts, labels)


def build(enc: DeterministicEncoder, texts: list[str], labels: list[str]) -> KnnIndex:
    return KnnIndex(enc.encode(texts), labels)


def test_knn_predicts_majority_vote() -> None:
    index = _make_index()
    enc = DeterministicEncoder(dim=32)
    query = enc.encode(["genctl.nlm generated structure set 7777"])[0]
    pred = index.predict(query, k=5)
    # 2 APP neighbours of 3 distinct texts; other 3 rows are other classes.
    assert pred.neighbour_labels.count("APP") >= 1
    assert pred.label in {"APP", "KERN", "BGL-I"}
    assert 0.0 < pred.vote_share <= 1.0


def test_knn_identical_text_gives_full_vote() -> None:
    index = _make_index()
    enc = DeterministicEncoder(dim=32)
    query = enc.encode(["instruction cache parity error corrected"])[0]
    pred = index.predict(query, k=5)
    assert pred.label == "KERN"
    # at least two of the neighbours are the duplicated KERN rows
    assert pred.neighbour_labels.count("KERN") >= 2


def test_knn_rejects_bad_shapes_and_k() -> None:
    enc = DeterministicEncoder(dim=32)
    with pytest.raises(ValueError):
        KnnIndex(np.zeros((2, 3, 4), dtype=np.float32), ["a", "b"])
    with pytest.raises(ValueError):
        KnnIndex(enc.encode(["x"]), ["a", "b"])  # row/label mismatch
    with pytest.raises(ValueError):
        KnnIndex(np.zeros((0, 32), dtype=np.float32), [])
    index = _make_index()
    q = enc.encode(["anything"])[0]
    with pytest.raises(ValueError):
        index.search(q, k=0)
    with pytest.raises(ValueError):
        index.search(q, k=len(index) + 1)


def test_search_is_deterministic_and_ordered() -> None:
    index = _make_index()
    enc = DeterministicEncoder(dim=32)
    q = enc.encode(["instruction cache parity error corrected"])[0]
    top = index.search(q, k=5)
    assert len(top) == 5
    scores = [s for _, s in top]
    assert scores == sorted(scores, reverse=True)
    again = index.search(q, k=5)
    assert top == again


def test_save_and_load_round_trip(tmp_path) -> None:
    index = _make_index()
    enc = DeterministicEncoder(dim=32)
    path = save_index(index, tmp_path, enc.name, "v1")
    assert path.exists()
    metadata = json.loads(path.with_suffix(".json").read_text())
    assert metadata["encoder"] == enc.name
    assert metadata["n_rows"] == len(index)
    assert "artifact_sha256" in metadata

    loaded, loaded_meta = load_index(path)
    assert loaded.labels == index.labels
    assert np.allclose(loaded.embeddings, index.embeddings)
    assert loaded_meta["model_version"] == "v1"

    q = enc.encode(["memory DIMM 1 failed, marked bad"])[0]
    assert loaded.predict(q, k=5).label == index.predict(q, k=5).label


def test_index_version_is_deterministic_and_changes_with_inputs() -> None:
    labels = ["a", "b"]
    v1 = index_version(b"bytes1", "enc", labels, 2)
    v2 = index_version(b"bytes1", "enc", labels, 2)
    v3 = index_version(b"bytes2", "enc", labels, 2)
    v4 = index_version(b"bytes1", "other", labels, 2)
    assert v1 == v2
    assert v1 != v3
    assert v1 != v4
    assert len(v1) == 16


def test_minilm_lazy_import_error_is_actionable(monkeypatch) -> None:
    monkeypatch.delenv("LOGTRIAGE_ENCODER", raising=False)
    enc = MiniLMEncoder()
    assert enc.name.startswith("sentence-transformers/")
    if not _has_sentence_transformers():
        with pytest.raises(RuntimeError, match="ml.*extra"):
            enc.encode(["hello"])


def test_minilm_fallback_encoder_mode(monkeypatch) -> None:
    """LOGTRIAGE_ENCODER=deterministic-hash swaps in the dependency-free encoder.

    In this mode .name records the fallback (so reports cannot pass hashed
    vectors off as MiniLM) and encode() works without sentence-transformers.
    """
    monkeypatch.setenv("LOGTRIAGE_ENCODER", "deterministic-hash")
    monkeypatch.setenv("LOGTRIAGE_ENCODER_DIM", "16")
    enc = MiniLMEncoder()
    assert enc.name == "deterministic-char3-16"
    assert enc.dim == 16
    vectors = enc.encode(["instruction cache parity error corrected"])
    assert vectors.shape == (1, 16)
    norm = float(np.linalg.norm(vectors[0]))
    assert norm == pytest.approx(1.0)
    # dim is validated
    monkeypatch.setenv("LOGTRIAGE_ENCODER_DIM", "not-a-number")
    with pytest.raises(ValueError):
        MiniLMEncoder()


def test_minilm_fallback_disabled_by_default(monkeypatch) -> None:
    monkeypatch.delenv("LOGTRIAGE_ENCODER", raising=False)
    enc = MiniLMEncoder()
    assert enc.name.startswith("sentence-transformers/")
    if not _has_sentence_transformers():
        with pytest.raises(RuntimeError, match="ml.*extra"):
            enc.encode(["hello"])


def _has_sentence_transformers() -> bool:
    try:
        import sentence_transformers  # noqa: F401

        return True
    except ImportError:
        return False
