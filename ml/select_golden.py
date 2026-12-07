"""Golden-set selection CLI.

Writes ``data/golden.json``: the indices, labels, texts and a SHA-256 of the
golden rows. This script only SELECTS the lines; it does not verify that a
human reviewed them. The manual-review checklist
(docs/golden-set-review.md) must be completed by a person before any result
is described as "hand-checked".
"""

import argparse
import hashlib
import json
from pathlib import Path

from ml.bgl import parse_bgl_file
from ml.classes import ClassMap, apply_class_map, load_class_map
from ml.splits import GOLDEN_SEED, GOLDEN_SET_SIZE, select_golden_set, time_split


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Select the golden test set")
    parser.add_argument("file", help="path to a BGL log file (downloaded from Loghub)")
    parser.add_argument("--classes", default="data/classes.json")
    parser.add_argument("--out", default="data/golden.json")
    parser.add_argument("--size", type=int, default=GOLDEN_SET_SIZE)
    parser.add_argument("--seed", type=int, default=GOLDEN_SEED)
    args = parser.parse_args(argv)

    records = parse_bgl_file(args.file)
    if not records:
        parser.error(f"no parseable BGL lines in {args.file}")
    class_map: ClassMap = load_class_map(args.classes)
    split = time_split(records)
    indices = select_golden_set(records, split, size=args.size, seed=args.seed)

    rows = [
        {
            "index": i,
            "final_label": apply_class_map([records[i]], class_map)[0],
            "raw_label": records[i].label,
            "device_id": records[i].device_id,
            "timestamp_epoch": records[i].timestamp_epoch,
            "text": records[i].text,
        }
        for i in indices
    ]
    payload = {
        "source_sha256": hashlib.sha256(Path(args.file).read_bytes()).hexdigest(),
        "seed": args.seed,
        "size": len(rows),
        "reviewed": False,  # flipped by a human, never by a script
        "rows": rows,
    }
    out = Path(args.out)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"size": len(rows), "out": str(out)}))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
