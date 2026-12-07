"""Tests for ml.prepare_data CLI (manifest + classes.json output)."""

import json
import subprocess
import sys


def write_sample(path) -> None:
    lines = [
        "1117848516.596969 R02-M-N0-J - KERN normal message 1",
        "1117848517.123456 R02-M-N0-C APPSTART TERM app started pid 42",
        "1117848518.000001 R02-M-N1-J KERNDTLB KERN tlb error",
        "1117848519.999999 R02-M-N2-J GENERATED BGL synthetic",
        "1117848520.111111 R02-M-N3-J APPCRASH TERM crashed",
    ]
    path.write_text("\n".join(lines) + "\n")


def run_cli(source, out, top_k=None):
    argv = ["python", "-m", "ml.prepare_data", str(source), "--out", str(out)]
    if top_k is not None:
        argv += ["--top-k", str(top_k)]
    return subprocess.run([sys.executable, *argv[1:]], capture_output=True, text=True)


def test_prepare_data_writes_classes_and_manifest(tmp_path) -> None:
    src = tmp_path / "bgl.log"
    out = tmp_path / "data"
    write_sample(src)
    result = run_cli(src, out, top_k=2)
    assert result.returncode == 0, result.stderr

    classes = json.loads((out / "classes.json").read_text())
    manifest = json.loads((out / "manifest.json").read_text())
    assert set(classes) == {"classes", "mapping", "raw_counts", "top_k"}
    assert manifest["total_lines"] == 5
    assert manifest["source"] == "bgl.log"
    assert len(manifest["source_sha256"]) == 64
    assert manifest["normal_label"] == "normal"
    # APPSTART appears twice, so with top_k=2 it and one other stay themselves
    assert "other_alert" in classes["classes"]
    assert "normal" in classes["classes"]


def test_prepare_data_empty_file_errors(tmp_path) -> None:
    src = tmp_path / "empty.log"
    src.write_text("\n\n")
    out = tmp_path / "data"
    result = run_cli(src, out)
    assert result.returncode != 0
    assert "no parseable" in result.stderr


def test_prepare_data_counts_match(tmp_path) -> None:
    src = tmp_path / "bgl.log"
    out = tmp_path / "data"
    write_sample(src)
    run_cli(src, out, top_k=1)
    classes = json.loads((out / "classes.json").read_text())
    manifest = json.loads((out / "manifest.json").read_text())
    assert sum(classes["raw_counts"].values()) == manifest["total_lines"]
    assert sum(manifest["final_counts"].values()) == manifest["total_lines"]
