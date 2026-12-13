"""Stage-2 embeddings: text encoders and a cosine kNN classifier.

Stage 2 embeds each log line with all-MiniLM-L6-v2 and classifies via kNN
(k = 10) over labelled TRAIN rows only — never validation or test rows.

Constraints honoured here:

- sentence-transformers downloads a model (~90 MB) and needs real RAM, so
  the import is lazy and behind ``MiniLMEncoder``; unit tests use the pure
  ``DeterministicEncoder`` so no model download happens on the small VM.
- Qdrant upload is a separate lazy function in ``build_index``; the local
  ``KnnIndex`` supports the same cosine math in-process.
"""

import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Opt-in escape hatch for environments where sentence-transformers cannot be
# installed (e.g. the small dev VM). When LOGTRIAGE_ENCODER=deterministic-hash,
# MiniLMEncoder delegates to DeterministicEncoder and reports it in .name, so
# any report built on it states the truth instead of silently pretending to be
# MiniLM. Never set this for real quality measurements.
FALLBACK_ENCODER_ENV = "LOGTRIAGE_ENCODER"
FALLBACK_ENCODER_VALUE = "deterministic-hash"
FALLBACK_ENCODER_DIM_ENV = "LOGTRIAGE_ENCODER_DIM"


def _fallback_requested() -> bool:
    return (
        os.environ.get(FALLBACK_ENCODER_ENV, "").strip().lower()
        == FALLBACK_ENCODER_VALUE
    )


def _fallback_dim() -> int:
    raw = os.environ.get(FALLBACK_ENCODER_DIM_ENV, "").strip()
    if not raw:
        return 64
    dim = int(raw)
    if dim <= 0:
        raise ValueError(f"{FALLBACK_ENCODER_DIM_ENV} must be a positive integer")
    return dim


if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class Encoder(Protocol):
    """Encodes text into L2-normalized float32 vectors."""

    @property
    def name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def encode(self, texts: list[str]) -> np.ndarray: ...


class DeterministicEncoder:
    """Hash-bag-of-char-grams encoder, deterministic and dependency-free.

    NOT a semantic model — it exists so unit tests and CI can exercise the
    kNN plumbing without downloading MiniLM. Real quality numbers come from
    ``MiniLMEncoder`` in a provisioned environment.
    """

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.name = f"deterministic-char3-{dim}"

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            lower = f" {text.lower().strip()} "
            for i in range(len(lower) - 2):
                gram = lower[i : i + 3]
                idx = int(hashlib.sha256(gram.encode()).hexdigest(), 16) % self.dim
                vectors[row, idx] += 1.0
        return _l2_normalize(vectors)


class MiniLMEncoder:
    """all-MiniLM-L6-v2 via sentence-transformers (lazy import, lazy load).

    The model downloads on first use; this must run in CI or a provisioned
    worker, not on the small dev VM.

    If ``LOGTRIAGE_ENCODER=deterministic-hash`` is set, this encoder wraps
    :class:`DeterministicEncoder` instead and ``.name`` says so, so downstream
    reports can never present hashed vectors as MiniLM embeddings.
    """

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self._model_name = model_name
        self._model: Any = None
        self._fallback: DeterministicEncoder | None = None
        if _fallback_requested():
            self._fallback = DeterministicEncoder(dim=_fallback_dim())

    @property
    def name(self) -> str:
        if self._fallback is not None:
            return self._fallback.name
        return self._model_name

    @property
    def dim(self) -> int:
        if self._fallback is not None:
            return self._fallback.dim
        self._ensure_model()
        return int(self._model.get_sentence_embedding_dimension())

    def _ensure_model(self) -> "SentenceTransformer":
        if self._fallback is not None:
            raise RuntimeError(
                "MiniLMEncoder is running the deterministic-hash fallback; "
                "sentence-transformers is not used in this mode"
            )
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - env dependent
                raise RuntimeError(
                    "sentence-transformers is not installed; install the 'ml' "
                    "extra to use MiniLMEncoder (or set "
                    f"{FALLBACK_ENCODER_ENV}={FALLBACK_ENCODER_VALUE} for the "
                    "deterministic fallback)"
                ) from exc
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        if self._fallback is not None:
            return self._fallback.encode(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        model = self._ensure_model()
        raw: Any = model.encode(
            texts,
            batch_size=64,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return _l2_normalize(_as_float_matrix(raw))


def _as_float_matrix(raw: Any) -> np.ndarray:
    """Convert a provider-returned embedding batch to a typed float32 matrix."""
    typed: np.ndarray = np.array(raw, dtype=np.float32)
    result: np.ndarray = np.zeros_like(typed)
    result[:] = typed
    return result


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    divided: np.ndarray = vectors / norms
    return divided.astype(np.float32)


@dataclass(frozen=True)
class KnnPrediction:
    """Outcome of a kNN vote for one line."""

    label: str
    vote_share: float  # fraction of neighbours agreeing with the top label
    neighbour_labels: list[str]


class KnnIndex:
    """Cosine kNN over labelled vectors (train rows only).

    Embeddings are assumed L2-normalized, so cosine similarity is a dot
    product. Ties in similarity break by lower index for determinism.
    """

    def __init__(self, embeddings: np.ndarray, labels: list[str]) -> None:
        if embeddings.ndim != 2:
            raise ValueError("embeddings must be a 2-D array")
        if embeddings.shape[0] != len(labels):
            raise ValueError("embedding rows and labels must match")
        if len(labels) == 0:
            raise ValueError("kNN index needs at least one labelled row")
        self.embeddings = _l2_normalize(np.asarray(embeddings, dtype=np.float32))
        self.labels = list(labels)

    def __len__(self) -> int:
        return len(self.labels)

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Return the k best (row_index, cosine) pairs, best first."""
        if k <= 0:
            raise ValueError("k must be positive")
        if k > len(self.labels):
            raise ValueError(f"k={k} exceeds index size {len(self.labels)}")
        q = _l2_normalize(np.asarray(query, dtype=np.float32).reshape(1, -1))[0]
        scores = self.embeddings @ q
        order = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in order]

    def predict(self, query: np.ndarray, k: int) -> KnnPrediction:
        neighbours = self.search(query, k)
        label_counts = Counter(self.labels[i] for i, _ in neighbours)
        top_label, top_count = max(
            label_counts.items(), key=lambda item: (item[1], item[0])
        )
        return KnnPrediction(
            label=top_label,
            vote_share=top_count / k,
            neighbour_labels=[self.labels[i] for i, _ in neighbours],
        )


def save_index(
    index: KnnIndex,
    out_dir: str | Path,
    encoder_name: str,
    model_version: str,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist embeddings + labels + metadata; returns the .npz path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"knn-{model_version}.npz"
    np.savez(
        path,
        embeddings=index.embeddings,
        labels=np.asarray(index.labels),
    )
    metadata: dict[str, Any] = {
        "model_version": model_version,
        "encoder": encoder_name,
        "dim": int(index.embeddings.shape[1]),
        "n_rows": len(index.labels),
        "label_classes": sorted(set(index.labels)),
        **(extra_metadata or {}),
    }
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata["artifact_sha256"] = digest
    (out_dir / f"knn-{model_version}.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    return path


def load_index(path: str | Path) -> tuple[KnnIndex, dict[str, Any]]:
    """Load a saved kNN index and its metadata json (sitting next to it)."""
    path = Path(path)
    data = np.load(path, allow_pickle=False)
    index = KnnIndex(data["embeddings"], [str(x) for x in data["labels"]])
    metadata_path = path.with_suffix(".json")
    metadata: dict[str, Any] = json.loads(metadata_path.read_text())
    return index, metadata


def index_version(
    artifact_bytes: bytes,
    encoder_name: str,
    labels: list[str],
    n_rows: int,
) -> str:
    """Deterministic model_version from artifact bytes + provenance."""
    payload = json.dumps(
        {
            "kind": "knn-minilm-v1",
            "artifact_sha256": hashlib.sha256(artifact_bytes).hexdigest(),
            "encoder": encoder_name,
            "classes": sorted(set(labels)),
            "n_rows": n_rows,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]
