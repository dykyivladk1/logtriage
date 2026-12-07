"""Time-based split, leakage report and golden-set selection.

The spec's split rule: sort by timestamp, first 70% train, next 15%
validation, last 15% test. A random split would leak near-identical lines
into test and inflate every score, so the split is deterministic and purely
temporal. The leakage report counts how many test templates also appear in
train, and metrics must also be reported on unseen templates separately.
"""

import random
from collections import Counter
from dataclasses import dataclass

from ml.bgl import BglRecord
from ml.templates import template_of

TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
GOLDEN_SET_SIZE = 300
GOLDEN_SEED = 42


@dataclass(frozen=True)
class Split:
    """Indices into the original record list, per split."""

    train: list[int]
    val: list[int]
    test: list[int]


@dataclass(frozen=True)
class LeakageReport:
    """How much test template overlap exists; drives the unseen-template report."""

    total_test: int
    unseen_templates: int  # distinct test templates not present in train
    unseen_lines: int  # test lines whose template is not in train
    seen_lines: int
    # distinct test templates that also occur in train
    shared_templates: int
    total_test_templates: int


def time_split(records: list[BglRecord]) -> Split:
    """Split indices by timestamp order into 70/15/15.

    Ties on timestamp keep input order (stable sort), so the same input
    always yields the same split.
    """
    if not records:
        raise ValueError("cannot split an empty record list")
    order = sorted(
        range(len(records)),
        key=lambda i: (records[i].timestamp_epoch, i),
    )
    n = len(order)
    n_train = int(n * TRAIN_FRACTION)
    n_val = int(n * VAL_FRACTION)
    return Split(
        train=sorted(order[:n_train]),
        val=sorted(order[n_train : n_train + n_val]),
        test=sorted(order[n_train + n_val :]),
    )


def leakage_report(records: list[BglRecord], split: Split) -> LeakageReport:
    """Count test lines whose template also appears in the training split."""
    train_templates = {template_of(records[i].text) for i in split.train}
    test_template_counts: Counter[str] = Counter()
    unseen_lines = 0
    for i in split.test:
        tmpl = template_of(records[i].text)
        test_template_counts[tmpl] += 1
        if tmpl not in train_templates:
            unseen_lines += 1
    seen_lines = len(split.test) - unseen_lines
    return LeakageReport(
        total_test=len(split.test),
        unseen_templates=sum(
            1 for t in test_template_counts if t not in train_templates
        ),
        unseen_lines=unseen_lines,
        seen_lines=seen_lines,
        shared_templates=sum(1 for t in test_template_counts if t in train_templates),
        total_test_templates=len(test_template_counts),
    )


def select_golden_set(
    records: list[BglRecord],
    split: Split,
    size: int = GOLDEN_SET_SIZE,
    seed: int = GOLDEN_SEED,
) -> list[int]:
    """Pick a stratified-by-class sample of test indices for LLM-only runs.

    Deterministic for a given input and seed. Selection happens inside the
    test split only; nothing from train/val leaks into the golden set.
    """
    if size > len(split.test):
        raise ValueError(
            f"golden set size {size} exceeds test split size {len(split.test)}"
        )
    rng = random.Random(seed)
    by_class: dict[str, list[int]] = {}
    for i in split.test:
        by_class.setdefault(records[i].label, []).append(i)

    # Proportional allocation, largest-remainder rounding so the total is
    # exactly `size`; then deterministic within-class sampling.
    quota = _proportional_quota({c: len(idxs) for c, idxs in by_class.items()}, size)
    chosen: list[int] = []
    for cls in sorted(by_class):
        pool = sorted(by_class[cls])
        rng.shuffle(pool)
        chosen.extend(pool[: quota.get(cls, 0)])
    return sorted(chosen)


def _proportional_quota(counts: dict[str, int], total: int) -> dict[str, int]:
    """Largest-remainder proportional allocation summing exactly to total."""
    n = sum(counts.values())
    raw = {c: counts[c] * total / n for c in counts}
    quota = {c: int(v) for c, v in raw.items()}
    remainder = total - sum(quota.values())
    # give leftover slots to the classes with the largest fractional parts,
    # ties broken by class name for determinism
    order = sorted(counts, key=lambda c: (-(raw[c] - quota[c]), c))
    for c in order[:remainder]:
        quota[c] += 1
    return quota
