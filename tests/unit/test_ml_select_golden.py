"""Tests for the golden-set selection CLI."""

import hashlib
import json

import pytest

from ml.select_golden import main

CLASSES_JSON = json.dumps(
    {
        "classes": ["normal", "KERNDTLB"],
        "mapping": {"normal": "normal", "KERNDTLB": "KERNDTLB"},
        "raw_counts": {},
        "top_k": 10,
    }
)

KEYS = ("index", "final_label", "raw_label", "device_id", "timestamp_epoch", "text")


def _write_bgl(path, n: int) -> None:
    lines = []
    for i in range(n):
        label = "-" if i % 5 < 4 else "KERNDTLB"
        epoch = 1116714583.061565 + i
        lines.append(
            f"{epoch:.6f} R00-M1-N0-C:J12-U11 {label} {label} job {i} step {i} done\n"
        )
    path.write_text("".join(lines))


N_LINES = 2400  # test split = 360 lines, enough for a 300-row golden set


def test_select_golden_writes_payload(tmp_path):
    src = tmp_path / "bgl.log"
    _write_bgl(src, N_LINES)
    classes = tmp_path / "classes.json"
    classes.write_text(CLASSES_JSON)
    out = tmp_path / "golden.json"
    code = main([str(src), "--classes", str(classes), "--out", str(out)])
    assert code == 0
    payload = json.loads(out.read_text())
    assert payload["size"] == 300
    assert payload["reviewed"] is False
    assert payload["seed"] == 42
    assert len(payload["rows"]) == 300
    row = payload["rows"][0]
    for key in KEYS:
        assert key in row
    # provenance hash matches the file
    assert payload["source_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()


def test_select_golden_is_reproducible(tmp_path):
    src = tmp_path / "bgl.log"
    _write_bgl(src, N_LINES)
    classes = tmp_path / "classes.json"
    classes.write_text(CLASSES_JSON)
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    main([str(src), "--classes", str(classes), "--out", str(a)])
    main([str(src), "--classes", str(classes), "--out", str(b)])
    assert json.loads(a.read_text())["rows"] == json.loads(b.read_text())["rows"]


def test_select_golden_errors_on_unparseable_file(tmp_path):
    src = tmp_path / "bad.log"
    src.write_text("garbage line\nanother garbage\n")
    classes = tmp_path / "classes.json"
    classes.write_text(
        json.dumps({"classes": [], "mapping": {}, "raw_counts": {}, "top_k": 10})
    )
    with pytest.raises(SystemExit):
        main([str(src), "--classes", str(classes), "--out", str(tmp_path / "g.json")])
