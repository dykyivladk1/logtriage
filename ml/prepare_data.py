"""Data preparation CLI: parse BGL logs, build the class map, write a manifest.

Usage:
    python -m ml.prepare_data <bgl.log> --out data/

Writes ``data/classes.json`` and ``data/manifest.json`` describing the parsed
lines. The time-based split, leakage report and golden set are separate
increments; this step only standardizes classes and records provenance.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from ml.bgl import NORMAL_LABEL, parse_bgl_file
from ml.classes import ClassMap, apply_class_map, build_class_map, save_class_map


def file_sha256(path: str) -> str:
    """Hash the source file so every downstream artifact records its provenance."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(
    source_path: str, source_sha256: str, class_map: ClassMap
) -> dict[str, object]:
    return {
        "source": Path(source_path).name,
        "source_sha256": source_sha256,
        "classes": class_map.classes,
        "mapping": class_map.mapping,
        "raw_counts": class_map.counts,
        "total_lines": sum(class_map.counts.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare BGL data for training")
    parser.add_argument("file", help="path to a BGL log file (downloaded from Loghub)")
    parser.add_argument("--out", default="data", help="output directory")
    parser.add_argument("--top-k", type=int, default=10, help="classes kept as-is")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = parse_bgl_file(args.file)
    if not records:
        parser.error(f"no parseable BGL lines in {args.file}")

    labels = [r.label for r in records]
    class_map = build_class_map(labels, top_k=args.top_k)
    final_counts = Counter(apply_class_map(records, class_map))
    save_class_map(class_map, out_dir / "classes.json")
    manifest = build_manifest(args.file, file_sha256(args.file), class_map)
    manifest["final_counts"] = dict(final_counts)
    manifest["normal_label"] = NORMAL_LABEL
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )

    print(json.dumps({"total_lines": len(records), "classes": class_map.classes}))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
