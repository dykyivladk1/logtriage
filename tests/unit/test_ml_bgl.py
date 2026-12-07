"""Tests for the BGL loader and class mapping.

All fixtures are synthetic BGL-shaped lines; no real Loghub data or real
company logs are used anywhere in the repository.
"""

import json

import pytest

from ml.bgl import NORMAL_LABEL, parse_bgl_file, parse_bgl_line
from ml.classes import (
    apply_class_map,
    build_class_map,
    load_class_map,
    save_class_map,
)


def bgl_line(epoch: str, node: str, label: str, kind: str, message: str) -> str:
    return f"{epoch} {node} {label} {kind} {message}"


def sample_records() -> list:
    lines = [
        bgl_line(
            "1117848516.596969",
            "R02-M-N0-J",
            "-",
            "InstructionFetchError",
            "foo 123 bar",
        ),
        bgl_line(
            "1117848517.123456", "R02-M-N0-C", "APPSTART", "TERM", "app starting pid 42"
        ),
        bgl_line(
            "1117848518.000001", "R02-M-N1-J", "KERNDTLB", "KERN", "tlb error at 0xdead"
        ),
        bgl_line(
            "1117848519.999999", "R02-M-N2-J", "GENERATED", "BGL", "synthetic event 7"
        ),
    ]
    records = [parse_bgl_line(ln) for ln in lines]
    assert all(r is not None for r in records)
    return [r for r in records if r is not None]


def test_normal_label_resolution() -> None:
    record = parse_bgl_line(
        bgl_line(
            "1117848516.596969", "R02-M-N0-J", "-", "InstructionFetchError", "msg body"
        )
    )
    assert record is not None
    assert record.label == NORMAL_LABEL


def test_alert_label_is_captured() -> None:
    record = parse_bgl_line(
        bgl_line(
            "1117848517.123456", "R02-M-N0-C", "APPSTART", "TERM", "app starting pid 42"
        )
    )
    assert record is not None
    assert record.label == "APPSTART"


def test_label_fields_stripped_from_feature_text() -> None:
    """The class label and alert-kind fields must never appear in model features."""
    record = parse_bgl_line(
        bgl_line(
            "1117848518.000001", "R02-M-N1-J", "KERNDTLB", "KERN", "tlb error at 0xdead"
        )
    )
    assert record is not None
    assert "KERNDTLB" not in record.text
    assert record.text.startswith("tlb error")
    assert "R02-M-N1-J" not in record.text


def test_device_id_mapping() -> None:
    record = parse_bgl_line(
        bgl_line(
            "1117848519.999999", "R02-M-N2-J", "GENERATED", "BGL", "synthetic event 7"
        )
    )
    assert record is not None
    assert record.device_id == "device-R02-M-N2-J"


def test_unparseable_line_returns_none() -> None:
    assert parse_bgl_line("this is not a bgl line at all") is None
    assert parse_bgl_line("") is None


def test_lowercase_alert_is_not_a_label() -> None:
    """Only uppercase tokens count as alert categories; anything else is not a label."""
    record = parse_bgl_line("1117848516.596969 R02-M-N0-J lowercase-alert KERN msg")
    assert record is None


def test_parse_file_roundtrip(tmp_path) -> None:
    lines = [
        bgl_line(
            "1117848516.596969", "R02-M-N0-J", "-", "InstructionFetchError", "a 1"
        ),
        "",
        bgl_line("1117848517.123456", "R02-M-N0-C", "APPSTART", "TERM", "b 2"),
        "garbage line without format",
    ]
    path = tmp_path / "sample.log"
    path.write_text("\n".join(lines) + "\n")
    records = parse_bgl_file(str(path))
    assert len(records) == 2  # blank and garbage lines skipped
    assert [r.label for r in records] == [NORMAL_LABEL, "APPSTART"]


def test_class_map_keeps_top_k_and_merges_rest() -> None:
    labels = ["A", "A", "A", "B", "B", "C", "D", NORMAL_LABEL]
    class_map = build_class_map(labels, top_k=2)
    # A and B are the top two alert categories and stay themselves; C and D
    # merge into other_alert; normal stays normal.
    assert class_map.mapping == {
        "A": "A",
        "B": "B",
        "C": "other_alert",
        "D": "other_alert",
        NORMAL_LABEL: NORMAL_LABEL,
    }
    assert class_map.classes == sorted({"A", "B", "other_alert", NORMAL_LABEL})


def test_class_map_tiebreak_is_deterministic() -> None:
    """Equal counts sort alphabetically so two runs produce the same classes."""
    m1 = build_class_map(["B", "B", "A", "A"], top_k=1)
    m2 = build_class_map(["A", "A", "B", "B"], top_k=1)
    assert m1.mapping == m2.mapping
    assert m1.mapping["A"] == "A"  # alphabetically first wins the tie


def test_class_map_normal_never_merges() -> None:
    labels = [NORMAL_LABEL] * 100 + ["X", "Y"]
    class_map = build_class_map(labels, top_k=1)
    assert class_map.mapping[NORMAL_LABEL] == NORMAL_LABEL
    # X and Y tie at 1 count each; only one slot, alphabetical winner stays,
    # the loser merges into other_alert.
    assert class_map.mapping["X"] == "X"
    assert class_map.mapping["Y"] == "other_alert"


def test_save_and_load_class_map(tmp_path) -> None:
    class_map = build_class_map(sample_records_labels(), top_k=2)
    path = tmp_path / "classes.json"
    save_class_map(class_map, path)
    payload = json.loads(path.read_text())
    assert set(payload) == {"classes", "mapping", "raw_counts", "top_k"}
    assert load_class_map(path) == class_map


def sample_records_labels() -> list[str]:
    return [r.label for r in sample_records()]


def test_apply_class_map_unknown_label_falls_to_other_alert() -> None:
    class_map = build_class_map(["A", NORMAL_LABEL], top_k=1)
    assert apply_class_map([], class_map) == []
    assert apply_class_map([type("R", (), {"label": "UNSEEN"})()], class_map) == [
        "other_alert"
    ]


@pytest.mark.parametrize(
    ("label", "expected"),
    [("A", "A"), ("Z", "other_alert"), (NORMAL_LABEL, NORMAL_LABEL)],
)
def test_apply_class_map_parametrized(label: str, expected: str) -> None:
    class_map = build_class_map(["A", NORMAL_LABEL], top_k=1)
    record = parse_bgl_line(
        bgl_line(
            "1117848516.596969",
            "R02-M-N0-J",
            label if label != NORMAL_LABEL else "-",
            "KERN",
            "msg",
        )
    )
    assert record is not None
    assert apply_class_map([record], class_map) == [expected]
