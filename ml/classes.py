"""Class mapping for BGL labels.

The spec keeps the top-K alert categories by count and merges the rest into
``other_alert``. The final class list (with counts and the mapping from raw
BGL categories) is written to ``ml/classes.json`` so training, evaluation and
the deployed model all reference the same classes.
"""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ml.bgl import NORMAL_LABEL, BglRecord

# how many frequent alert categories stay as their own class
TOP_K = 10


@dataclass(frozen=True)
class ClassMap:
    """Raw category -> final class, with the final class list."""

    mapping: dict[str, str]  # raw BGL category -> final class name
    classes: list[str]  # final class names, sorted
    counts: dict[str, int]  # raw category -> line count


def build_class_map(labels: list[str], top_k: int = TOP_K) -> ClassMap:
    """Map top-``top_k`` alert categories to themselves, the rest to other_alert.

    ``labels`` are raw BGL categories with "-" already resolved to "normal".
    """
    counts = Counter(labels)
    alert_counts = {c: n for c, n in counts.items() if c != NORMAL_LABEL}
    top = sorted(alert_counts, key=lambda c: (-alert_counts[c], c))[:top_k]
    top_set = set(top)

    mapping: dict[str, str] = {}
    for label in counts:
        if label == NORMAL_LABEL:
            mapping[label] = NORMAL_LABEL
        elif label in top_set:
            mapping[label] = label
        else:
            mapping[label] = "other_alert"
    classes = sorted(set(mapping.values()))
    return ClassMap(mapping=mapping, classes=classes, counts=dict(counts))


def save_class_map(class_map: ClassMap, path: str | Path) -> None:
    """Write classes.json: final classes, mapping and raw counts."""
    payload = {
        "classes": class_map.classes,
        "mapping": class_map.mapping,
        "raw_counts": class_map.counts,
        "top_k": TOP_K,
    }
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_class_map(path: str | Path) -> ClassMap:
    """Read classes.json back into a ClassMap (used by training and eval)."""
    payload = json.loads(Path(path).read_text())
    return ClassMap(
        mapping=payload["mapping"],
        classes=payload["classes"],
        counts=payload["raw_counts"],
    )


def apply_class_map(records: list[BglRecord], class_map: ClassMap) -> list[str]:
    """Return the final class for each record; unknown labels map to other_alert."""
    return [class_map.mapping.get(r.label, "other_alert") for r in records]
