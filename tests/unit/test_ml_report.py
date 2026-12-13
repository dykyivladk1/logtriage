"""Unit tests for the eval report renderer (eval.md + eval.json)."""

import json
from pathlib import Path

import pytest

from ml.report import (
    _ablation_section,
    _comparison_table,
    _confusion_table,
    _cost_ratio,
    _fmt,
    _sweep_section,
    _targets_section,
    build_provenance,
    render_markdown,
    write_reports,
)


def sample_payload() -> dict:
    return {
        "generated_at": "2026-12-12T10:00:00+00:00",
        "subset": "golden",
        "subset_size": 300,
        "test_size": 2000,
        "mock_llm": False,
        "provenance": {
            "generated_at": "2026-12-12T10:00:00+00:00",
            "dataset": {"path": "data/BGL.log", "sha256": "abc123"},
            "classes_path": "data/classes.json",
            "split_sizes": {"train": 700, "val": 150, "test": 150},
            "model_versions": {"baseline": "v1", "knn": "v2", "llm": "glm"},
        },
        "approaches": {
            "baseline": {
                "n_rows": 300,
                "macro_f1": 0.9,
                "per_class": {"KERN": {"precision": 1.0, "recall": 0.8, "f1": 0.889}},
                "confusion": {
                    "KERN": {"KERN": 8, "normal": 2},
                    "normal": {"KERN": 0, "normal": 5},
                },
                "unseen_template": {"n_rows": 40, "macro_f1": 0.7},
                "latency_ms": {"p50": 0.5, "p95": 1.2},
            },
            "embeddings": {
                "n_rows": 300,
                "macro_f1": 0.85,
                "per_class": {},
                "confusion": {},
                "unseen_template": {"n_rows": 40, "macro_f1": 0.6},
                "latency_ms": {"p50": 2.0, "p95": 4.0},
            },
            "llm_only": {
                "n_rows": 300,
                "macro_f1": 0.95,
                "per_class": {},
                "confusion": {},
                "unseen_template": {"n_rows": 40, "macro_f1": 0.9},
                "latency_ms": {"p50": 900.0, "p95": 1500.0},
                "llm_calls_per_1000": 1000.0,
                "cost_per_1000_usd": 0.5,
            },
            "cascade": {
                "n_rows": 300,
                "macro_f1": 0.93,
                "per_class": {},
                "confusion": {},
                "unseen_template": {"n_rows": 40, "macro_f1": 0.85},
                "latency_ms": {"p50": 1.0, "p95": 3.0},
                "llm_calls_per_1000": 120.0,
                "cost_per_1000_usd": 0.06,
                "stage_shares": {"baseline": 0.7, "embedding": 0.2, "llm": 0.1},
                "cache_hits": 9,
            },
        },
        "full_test_cheap": {
            "baseline": {
                "n_rows": 2000,
                "macro_f1": 0.88,
                "unseen_template": {"n_rows": 300, "macro_f1": 0.65},
                "latency_ms": {"p50": 0.6, "p95": 1.4},
            }
        },
        "threshold_sweep": {
            "split": "validation",
            "llm_only_val_macro_f1": 0.96,
            "tolerance": 0.02,
            "n_points": 2,
            "points": [
                {
                    "tau1": 0.9,
                    "tau2": 0.8,
                    "n_rows": 150,
                    "macro_f1": 0.94,
                    "stage_shares": {"baseline": 0.7, "embedding": 0.2, "llm": 0.1},
                    "llm_calls_per_1000": 100.0,
                    "cost_per_1000_usd": 0.05,
                    "cache_hit_rate": 0.4,
                }
            ],
            "selected": {
                "tau1": 0.9,
                "tau2": 0.8,
                "n_rows": 150,
                "macro_f1": 0.94,
                "stage_shares": {"baseline": 0.7, "embedding": 0.2, "llm": 0.1},
                "llm_calls_per_1000": 100.0,
                "cost_per_1000_usd": 0.05,
                "cache_hit_rate": 0.4,
            },
        },
        "cache_ablation": {
            "with_cache": {
                "macro_f1": 0.93,
                "llm_calls_per_1000": 120.0,
                "cost_per_1000_usd": 0.06,
                "cache_hits": 9,
            },
            "without_cache": {
                "macro_f1": 0.93,
                "llm_calls_per_1000": 1000.0,
                "cost_per_1000_usd": 0.5,
                "cache_hits": 0,
            },
        },
    }


@pytest.mark.unit
def test_fmt_renders_missing_as_na_not_zero() -> None:
    assert _fmt(None) == "n/a"
    assert _fmt(float("nan")) == "n/a"
    assert _fmt(5) == "5"
    assert _fmt(0.12345) == "0.1235"


@pytest.mark.unit
def test_comparison_table_rows_for_all_approaches() -> None:
    table = _comparison_table(sample_payload())
    for title in ("Baseline only", "Embeddings only", "LLM only", "Cascade"):
        assert title in table
    assert "0.9" in table
    assert "120.0" in table  # cascade calls/1k


@pytest.mark.unit
def test_confusion_table_alignment() -> None:
    table = _confusion_table(
        {"KERN": {"KERN": 8, "normal": 2}, "normal": {"KERN": 0, "normal": 5}}
    )
    assert table.splitlines()[0] == "| truth \\ pred | KERN | normal |"
    assert "| KERN | 8 | 2 |" in table


@pytest.mark.unit
def test_sweep_section_reports_selection_and_reference() -> None:
    section = _sweep_section(sample_payload()["threshold_sweep"])
    assert "VALIDATION" in section
    assert "tau1=0.9 tau2=0.8" in section
    assert "0.96" in section


@pytest.mark.unit
def test_ablation_section_marks_equal_f1_requirement() -> None:
    section = _ablation_section(sample_payload()["cache_ablation"])
    assert "cache must change calls/cost, not labels" in section
    assert "1000.0" in section


@pytest.mark.unit
def test_sweep_section_renders_cost_f1_frontier() -> None:
    sweep = sample_payload()["threshold_sweep"]
    sweep["cost_f1_frontier"] = [sweep["selected"]]
    section = _sweep_section(sweep)
    assert "Cost-vs-F1 frontier" in section
    assert "| 0.9 | 0.8 |" in section


@pytest.mark.unit
def test_targets_section_computes_gap_and_ratio() -> None:
    payload = sample_payload()
    section = _targets_section(payload)
    # gap = 0.95 - 0.93 = 0.02; ratio = 0.06 / 0.5 = 12%
    assert "0.02" in section
    assert "12.0%" in section


@pytest.mark.unit
def test_cost_ratio_none_when_llm_cost_is_zero_or_missing() -> None:
    payload = {
        "approaches": {
            "llm_only": {"cost_per_1000_usd": 0.0},
            "cascade": {"cost_per_1000_usd": 0.0},
        }
    }
    assert _cost_ratio(payload) is None
    assert _cost_ratio({"approaches": {}}) is None


@pytest.mark.unit
def test_render_includes_mock_warning_and_provenance(tmp_path: Path) -> None:
    payload = sample_payload()
    payload["mock_llm"] = True
    md = render_markdown(payload)
    assert "WARNING: mock LLM" in md
    assert "abc123" in md
    assert "train=700" in md
    assert "TARGET" in md


@pytest.mark.unit
def test_write_reports_emits_both_files(tmp_path: Path) -> None:
    json_path, md_path = write_reports(sample_payload(), tmp_path)
    payload = json.loads(json_path.read_text())
    assert payload["subset"] == "golden"
    md = md_path.read_text()
    assert md.startswith("# LogTriage evaluation report")
    assert "## Provenance" in md


@pytest.mark.unit
def test_build_provenance_hashes_real_file(tmp_path: Path) -> None:
    data = tmp_path / "BGL.log"
    data.write_bytes(b"line1\nline2\n")
    prov = build_provenance(
        data,
        tmp_path / "classes.json",
        {"train": 7, "val": 1, "test": 1},
        {"baseline": "v1"},
    )
    import hashlib

    assert prov["dataset"]["sha256"] == hashlib.sha256(b"line1\nline2\n").hexdigest()
    assert prov["split_sizes"] == {"train": 7, "val": 1, "test": 1}
    assert prov["generated_at"]  # real timestamp present
