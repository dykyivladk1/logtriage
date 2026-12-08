"""Build the stage-2 kNN index: embed TRAIN rows only, persist, optionally
upload to Qdrant.

The Qdrant path is a lazy function so this module imports cleanly without a
Qdrant server or the qdrant-client dependency; the upload is exercised in
CI or a provisioned environment, not on the small dev VM.
"""

import argparse
import hashlib
import io
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ml.bgl import parse_bgl_file
from ml.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    Encoder,
    KnnIndex,
    MiniLMEncoder,
    index_version,
    save_index,
)
from ml.templates import template_of


def build_knn_index(
    encoder: Encoder,
    train_texts: Sequence[str],
    train_labels: Sequence[str],
) -> KnnIndex:
    """Embed labelled train rows and build the kNN index.

    Only train rows are allowed: validation/test rows must never enter the
    neighbour pool, or stage-2 would leak labels it is later scored against.
    """
    if not train_texts or len(train_texts) != len(train_labels):
        raise ValueError("train texts and labels must be non-empty and match")
    embeddings = encoder.encode(list(train_texts))
    if embeddings.shape[0] != len(train_texts):
        raise ValueError("encoder returned the wrong number of rows")
    return KnnIndex(embeddings, list(train_labels))


def upload_to_qdrant(
    index: KnnIndex,
    collection: str,
    url: str,
    batch_size: int = 512,
) -> int:
    """Upload the index to a Qdrant collection; returns the point count.

    Requires the 'ml' extra (qdrant-client) and a running server.
    """
    try:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, PointStruct, VectorParams
    except ImportError as exc:  # pragma: no cover - env dependent
        raise RuntimeError(
            "qdrant-client is not installed; install the 'ml' extra"
        ) from exc

    client = QdrantClient(url=url)
    if not client.collection_exists(collection):
        client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(
                size=int(index.embeddings.shape[1]),
                distance=Distance.COSINE,
            ),
        )
    uploaded = 0
    labels = index.labels
    for start in range(0, len(labels), batch_size):
        end = min(start + batch_size, len(labels))
        points = [
            PointStruct(
                id=start + offset,
                vector=index.embeddings[start + offset].tolist(),
                payload={"label": labels[start + offset]},
            )
            for offset in range(end - start)
        ]
        client.upsert(collection_name=collection, points=points)
        uploaded += len(points)
    return uploaded


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bgl-file", required=True, help="path to the BGL log file")
    parser.add_argument("--classes", required=True, help="path to classes.json")
    parser.add_argument("--out-dir", default="artifacts", help="output directory")
    parser.add_argument(
        "--encoder",
        default=DEFAULT_EMBEDDING_MODEL,
        help="sentence-transformers model name",
    )
    parser.add_argument("--collection", help="Qdrant collection to upload to")
    parser.add_argument("--qdrant-url", help="Qdrant server URL for upload")
    args = parser.parse_args(argv)

    from ml.classes import load_class_map
    from ml.splits import time_split

    records = parse_bgl_file(args.bgl_file)
    class_map = load_class_map(args.classes)
    known = [r for r in records if r.label in class_map.mapping]
    split = time_split(known)
    train_records = [known[i] for i in split.train]
    train_labels = [class_map.mapping[r.label] for r in train_records]

    encoder: Encoder = MiniLMEncoder(args.encoder)
    index = build_knn_index(
        encoder,
        [r.text for r in train_records],
        train_labels,
    )
    buf = io.BytesIO()
    np.save(buf, index.embeddings, allow_pickle=False)
    model_version = index_version(
        buf.getvalue(), encoder.name, index.labels, len(index)
    )
    metadata_extra = {
        "bgl_file_sha256": file_sha256(args.bgl_file),
        "classes_file": args.classes,
        "n_train": len(train_records),
        "n_parsed": len(records),
        "train_template_count": len({template_of(r.text) for r in train_records}),
    }
    path = save_index(index, args.out_dir, encoder.name, model_version, metadata_extra)
    print(json.dumps({"artifact": str(path), "model_version": model_version}))
    if args.collection and args.qdrant_url:
        uploaded = upload_to_qdrant(index, args.collection, args.qdrant_url)
        print(json.dumps({"qdrant_uploaded": uploaded}))
    return 0


def file_sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
