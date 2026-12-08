"""Train the stage-1 baseline on the time-split BGL data.

Usage:
    python -m ml.train_baseline <bgl.log> --classes data/classes.json \
        --out models/

Fits the TF-IDF + balanced-logistic baseline with calibration on the
validation split only (fit_baseline enforces this), saves the artifact and a
metrics json. Test labels are never touched here — test evaluation happens in
the separate eval command (plan step 15), so no test-based tuning is possible.
"""

import argparse
import json
from pathlib import Path

from ml.baseline import fit_baseline, save_baseline
from ml.bgl import parse_bgl_file
from ml.classes import ClassMap, apply_class_map, load_class_map
from ml.splits import time_split


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", help="path to a BGL log file (downloaded from Loghub)")
    parser.add_argument("--classes", default="data/classes.json")
    parser.add_argument("--out", default="models")
    args = parser.parse_args(argv)

    records = parse_bgl_file(args.file)
    if not records:
        parser.error(f"no parseable BGL lines in {args.file}")
    class_map: ClassMap = load_class_map(args.classes)
    split = time_split(records)
    train = [records[i] for i in split.train]
    val = [records[i] for i in split.val]
    if not train or not val:
        parser.error("train and validation splits must both be non-empty")

    train_labels = apply_class_map(train, class_map)
    val_labels = apply_class_map(val, class_map)

    fitted = fit_baseline(
        train_texts=[r.text for r in train],
        train_labels=train_labels,
        val_texts=[r.text for r in val],
        val_labels=val_labels,
        classes=class_map.classes,
    )
    out_dir = Path(args.out)
    artifact_path = save_baseline(fitted, out_dir)
    (out_dir / "baseline-current.json").write_text(
        json.dumps(
            {
                "model_version": fitted.model_version,
                "artifact": artifact_path.name,
                "n_train": fitted.n_train,
                "n_val": fitted.n_val,
                "val_metrics": fitted.val_metrics.to_dict(),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "model_version": fitted.model_version,
                "n_train": fitted.n_train,
                "n_val": fitted.n_val,
                "val_macro_f1": fitted.val_metrics.macro_f1,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
