"""Tests for time split, leakage report and golden-set selection."""

import pytest

from ml.bgl import BglRecord
from ml.splits import (
    GOLDEN_SEED,
    leakage_report,
    select_golden_set,
    time_split,
)
from ml.templates import template_of


def rec(
    i: int, text: str = "msg", label: str = "normal", epoch: float | None = None
) -> BglRecord:
    return BglRecord(
        device_id="device-R00-M1-N0",
        timestamp_epoch=epoch if epoch is not None else float(i),
        label=label,
        text=text,
        raw=f"raw line {i}",
    )


# --- template extraction ---


def test_template_normalizes_numbers_and_hex():
    assert (
        template_of("job 42 done in 3.5s addr 0x00ff41")
        == "job <*> done in <*>.<*>s addr <*>"
    )


def test_template_is_stable_and_idempotent():
    t = template_of("session 12345 token deadbeef1234 value=7")
    assert t == template_of(t)
    assert "12345" not in t and "deadbeef1234" not in t


def test_template_preserves_words():
    assert (
        template_of("instruction cache parity error corrected")
        == "instruction cache parity error corrected"
    )


# --- time split ---


def test_time_split_proportions_and_order():
    records = [rec(i) for i in range(1000)]
    split = time_split(records)
    assert len(split.train) == 700
    assert len(split.val) == 150
    assert len(split.test) == 150
    # disjoint, cover everything
    assert len(set(split.train) | set(split.val) | set(split.test)) == 1000
    assert max(split.train) < min(split.val) <= max(split.val) < min(split.test)


def test_time_split_not_random():
    """Records constructed out of order still split by timestamp."""
    records = [rec(i) for i in [500, 100, 900, 200, 800]]
    split = time_split(records)
    # 70% of 5 = 3 train, 15% = 0 val, 2 test
    assert sorted(split.train) == [0, 1, 3]  # epochs 100, 200, 500
    assert split.val == []
    assert sorted(split.test) == [2, 4]  # epochs 800, 900


def test_time_split_ties_keep_input_order():
    records = [rec(0) for _ in range(10)]
    split = time_split(records)
    assert split.train == list(range(7))


def test_time_split_small_and_empty():
    split = time_split([rec(i) for i in range(10)])
    assert [len(split.train), len(split.val), len(split.test)] == [7, 1, 2]
    with pytest.raises(ValueError):
        time_split([])


# --- leakage report ---


def test_leakage_counts_seen_and_unseen():
    records = [
        rec(0, "job 1 finished"),  # train template
        rec(1, "job 2 finished"),  # train, same template
        rec(2, "parity error on dimm 4"),  # train (last by time)
        rec(3, "job 3 finished"),  # test, template seen in train
        rec(4, "network link down"),  # test, unseen template
        rec(5, "network link up"),  # test, unseen template
    ]
    split = time_split(records)
    assert split.test == [4, 5]
    report = leakage_report(records, split)
    assert report.total_test == 2
    assert report.unseen_lines == 2
    assert report.seen_lines == 0
    assert report.unseen_templates == 2
    assert report.shared_templates == 0
    assert report.total_test_templates == 2


def test_leakage_identifies_shared_template_via_normalization():
    records = [
        rec(0, "job 111 finished ok"),
        rec(1, "filler one"),
        rec(2, "filler two"),
        rec(3, "job 42 finished ok"),  # test, same template as train line
    ]
    split = time_split(records)
    assert split.test == [2, 3]
    report = leakage_report(records, split)
    assert report.seen_lines == 1 and report.unseen_lines == 1


# --- golden set ---


def test_golden_set_size_and_from_test_only():
    records = [rec(i, label="normal" if i % 2 == 0 else "KERNEL") for i in range(1000)]
    split = time_split(records)
    golden = select_golden_set(records, split, size=100, seed=GOLDEN_SEED)
    assert len(golden) == 100
    assert set(golden) <= set(split.test)
    assert len(set(golden)) == 100


def test_golden_set_is_deterministic():
    records = [rec(i, label="normal" if i % 3 == 0 else "APPREAD") for i in range(500)]
    split = time_split(records)
    a = select_golden_set(records, split, size=50)
    b = select_golden_set(records, split, size=50)
    assert a == b


def test_golden_set_is_stratified_proportionally():
    # 9:1 normal:KERNEL in the test tail; golden set must roughly match.
    records = [rec(i, label="normal" if i % 10 < 9 else "KERNEL") for i in range(1000)]
    split = time_split(records)
    golden = select_golden_set(records, split, size=100)
    labels = [records[i].label for i in golden]
    normals = sum(1 for lab in labels if lab == "normal")
    assert 80 <= normals <= 95  # proportional allocation, tolerance for rounding


def test_golden_set_too_large_fails():
    records = [rec(i) for i in range(10)]
    split = time_split(records)
    with pytest.raises(ValueError):
        select_golden_set(records, split, size=5)
