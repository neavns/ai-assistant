"""Tests for static HTML evaluation dashboard generation."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from agent.evals.cli import app as eval_app
from agent.evals.dashboard import build_dashboard, load_eval_reports


def test_build_dashboard_embeds_reports_and_preserves_hardware(tmp_path: Path) -> None:
    results = tmp_path / ".eval_results"
    results.mkdir()
    sample = {
        "timestamp": "2026-12-20T17:03:52+00:00",
        "provider": "local",
        "model": "meta/muse-glimmer-1.5",
        "pass_rate": 1.0,
        "avg_turns_per_case": 15.92,
        "total_tokens": 381330,
        "total_latency_ms": 1384716.0,
        "hardware": {"gpu": "RTX 4090 24GB", "ram": "32GB", "os": "windows 11"},
        "cases": [{"case_id": "create_module", "test_passed": True, "total_turns": 6, "latency_ms": 1000}],
    }
    (results / "run1.json").write_text(json.dumps(sample), encoding="utf-8")
    (results / "invalid.json").write_text("{bad json", encoding="utf-8")

    loaded = load_eval_reports(results)
    assert len(loaded) == 1
    assert loaded[0]["hardware"]["gpu"] == "RTX 4090 24GB"

    out_dir = tmp_path / "docs"
    index_path, count = build_dashboard(results, out_dir)
    assert count == 1
    assert index_path.is_file()
    assert (out_dir / "eval_data.json").is_file()
    html = index_path.read_text(encoding="utf-8")
    assert "meta/muse-glimmer-1.5" in html
    assert "RTX 4090 24GB" in html
    assert "__EVAL_DATA_JSON__" not in html


def test_eval_cli_dashboard_command(tmp_path: Path) -> None:
    runner = CliRunner()
    res = runner.invoke(
        eval_app,
        ["dashboard", "--results-dir", str(tmp_path / "empty"), "--output-dir", str(tmp_path / "out")],
    )
    assert res.exit_code == 0
    assert (tmp_path / "out" / "index.html").is_file()
