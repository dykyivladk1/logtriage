"""Unit tests for the eval CLI sweep + markdown report wiring.

The CLI path is exercised with a synthetic BGL file, a trained baseline and
a kNN index built from the same synthetic data, and --mock-llm so nothing
touches a provider or the network. All numbers produced are plumbing smoke
values, asserted only for structure and honest provenance.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml.bgl import parse_bgl_file
from ml.eval import SWEEP_TAU1_VALUES, SWEEP_TAU2_VALUES, main
from ml.splits import time_split


def write_bgl(path: Path, n: int = 200) -> None:
    lines = []
    for i in range(n):
        alert = "-" if i % 3 else "KERN"
        text = (
            f"kernel tlb error {i} on node R02-M-N0-J"
            if alert != "-"
            else f"info heartbeat {i} generation 47"
        )
        # BGL format: timestamp node recyclers alerttype alertkind message
        ts = 1117848516.123456 + i
        lines.append(f"{ts:.6f} R02-M-N0-J {alert} KERN {text}\n")
    path.write_text("".join(lines))


def train_baseline(records: Any, model_dir: Path) -> str:
    from ml.baseline import fit_baseline, save_baseline

    split = time_split(records)
    classes = ["normal", "KERN"]
    fitted = fit_baseline(
        train_texts=[records[i].text for i in split.train],
        train_labels=[records[i].label for i in split.train],
        val_texts=[records[i].text for i in split.val],
        val_labels=[records[i].label for i in split.val],
        classes=classes,
    )
    save_baseline(fitted, model_dir)
    return fitted.model_version


def build_knn(records: Any, model_dir: Path, version: str) -> None:
    from ml.embeddings import KnnIndex, save_index

    split = time_split(records)
    train = [records[i] for i in split.train]
    vectors = np.zeros((len(train), 8), dtype=np.float32)
    for row, record in enumerate(train):
        vectors[row, 0 if record.label == "KERN" else 1] = 1.0
        vectors[row, 4:] = 0.1  # keep the matrix non-degenerate
    save_index(KnnIndex(vectors, [r.label for r in train]), model_dir, "stub", version)


@pytest.mark.unit
def test_cli_writes_sweep_and_markdown_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Smoke run on a VM without sentence-transformers: opt into the documented
    # deterministic-hash fallback encoder (dim 8 matches the stub kNN index
    # below). The report's encoder name records this, so these numbers are
    # plumbing values, never quality measurements.
    monkeypatch.setenv("LOGTRIAGE_ENCODER", "deterministic-hash")
    monkeypatch.setenv("LOGTRIAGE_ENCODER_DIM", "8")
    bgl = tmp_path / "BGL.log"
    write_bgl(bgl)
    records = parse_bgl_file(str(bgl))
    assert len(records) == 200

    model_dir = tmp_path / "models"
    version = train_baseline(records, model_dir)
    build_knn(records, model_dir, version)
    (tmp_path / "classes.json").write_text(json.dumps(["normal", "KERN"]))

    out_json = tmp_path / "reports" / "eval.json"
    report_dir = tmp_path / "reports"
    rc = main(
        [
            str(bgl),
            "--model-dir",
            str(model_dir),
            "--classes",
            str(tmp_path / "classes.json"),
            "--subset",
            "full_test",
            "--mock-llm",
            "--sweep",
            "--report-dir",
            str(report_dir),
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0

    payload = json.loads(out_json.read_text())
    assert payload["mock_llm"] is True
    assert set(payload["approaches"]) == {
        "baseline",
        "embeddings",
        "llm_only",
        "cascade",
    }
    # sweep is present, marked validation-only, with a full grid
    sweep = payload["threshold_sweep"]
    assert sweep["split"] == "validation"
    assert len(sweep["points"]) == len(SWEEP_TAU1_VALUES) * len(SWEEP_TAU2_VALUES)
    # selection: mock LLM answers KERN always -> the sweep either selects a
    # point or records a selection error; it must never be silently missing
    assert sweep.get("selected") or sweep.get("selection_error")

    # provenance is real: dataset hash matches the file on disk
    import hashlib

    prov = payload["provenance"]
    assert prov["dataset"]["sha256"] == hashlib.sha256(bgl.read_bytes()).hexdigest()
    assert prov["split_sizes"] == {
        "train": len(time_split(records).train),
        "val": len(time_split(records).val),
        "test": len(time_split(records).test),
    }

    md = (report_dir / "eval.md").read_text()
    assert md.startswith("# LogTriage evaluation report")
    assert "WARNING: mock LLM" in md
    assert "Threshold sweep (validation split only)" in md
    assert prov["dataset"]["sha256"][:8] in md


@pytest.mark.unit
def test_cli_without_sweep_omits_sweep_section(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same fallback-encoder rationale as the sweep test above.
    monkeypatch.setenv("LOGTRIAGE_ENCODER", "deterministic-hash")
    monkeypatch.setenv("LOGTRIAGE_ENCODER_DIM", "8")
    bgl = tmp_path / "BGL.log"
    write_bgl(bgl, n=120)
    records = parse_bgl_file(str(bgl))
    model_dir = tmp_path / "models"
    version = train_baseline(records, model_dir)
    build_knn(records, model_dir, version)
    (tmp_path / "classes.json").write_text(json.dumps(["normal", "KERN"]))
    report_dir = tmp_path / "reports"
    rc = main(
        [
            str(bgl),
            "--model-dir",
            str(model_dir),
            "--classes",
            str(tmp_path / "classes.json"),
            "--subset",
            "full_test",
            "--mock-llm",
            "--report-dir",
            str(report_dir),
        ]
    )
    assert rc == 0
    payload = json.loads((tmp_path / "reports" / "eval.json").read_text())
    assert "threshold_sweep" not in payload
    md = (report_dir / "eval.md").read_text()
    assert "Threshold sweep" not in md
