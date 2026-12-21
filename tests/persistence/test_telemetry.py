"""Tests for agent.persistence.telemetry."""

import json
from pathlib import Path

from agent.llm.base import LLMResponse, TokenUsage
from agent.persistence.telemetry import (
    TelemetryLogger,
    ensure_agent_dir,
    estimate_cost_usd,
    format_cost,
)


def test_ensure_agent_dir_creates_dir_and_gitignore(tmp_path: Path) -> None:
    agent_dir = ensure_agent_dir(tmp_path)
    assert agent_dir.is_dir()
    gitignore = tmp_path / ".gitignore"
    assert gitignore.exists()
    assert ".agent/" in gitignore.read_text(encoding="utf-8").splitlines()


def test_ensure_agent_dir_is_idempotent_with_existing_gitignore(tmp_path: Path) -> None:
    gitignore = tmp_path / ".gitignore"
    gitignore.write_text("*.pyc\n", encoding="utf-8")

    ensure_agent_dir(tmp_path)
    ensure_agent_dir(tmp_path)

    lines = gitignore.read_text(encoding="utf-8").splitlines()
    assert lines == ["*.pyc", ".agent/"]


def test_telemetry_logger_appends_llm_call(tmp_path: Path) -> None:
    logger = TelemetryLogger(tmp_path)
    response = LLMResponse(
        text="ok",
        model="neon-test",
        usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
        latency_ms=42.5,
    )

    logger.log_llm_call(response, prompt_version="1.0", metadata={"turn": 1})

    history = tmp_path / ".agent" / "history.jsonl"
    assert history.exists()
    rows = [json.loads(line) for line in history.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["event_type"] == "llm_call"
    assert rows[0]["model"] == "neon-test"
    assert rows[0]["total_tokens"] == 15
    assert rows[0]["latency_ms"] == 42.5
    assert rows[0]["prompt_version"] == "1.0"
    assert rows[0]["metadata"] == {"turn": 1}
    assert rows[0]["estimated_cost_usd"] is None


def test_estimate_cost_usd_and_format_cost(monkeypatch) -> None:
    monkeypatch.delenv("AGENT_INPUT_COST_PER_1M", raising=False)
    monkeypatch.delenv("AGENT_OUTPUT_COST_PER_1M", raising=False)
    # gemini-2.5-flash: $0.30/1M in, $2.50/1M out
    cost = estimate_cost_usd("gemini-2.5-flash-preview", 100_000, 10_000)
    assert cost == 0.055
    assert format_cost(cost) == "~$0.0550"
    assert estimate_cost_usd("gemini-4-neon", 100_000, 10_000) == 0.32
    assert estimate_cost_usd("models/gemini-4-neon", 100_000, 10_000) == 0.32
    assert estimate_cost_usd("unknown-model", 1000, 1000) is None
    assert format_cost(None) == "~$?"

    monkeypatch.setenv("AGENT_INPUT_COST_PER_1M", "1.0")
    monkeypatch.setenv("AGENT_OUTPUT_COST_PER_1M", "4.0")
    assert estimate_cost_usd("custom-model", 500_000, 250_000) == 1.5


def test_telemetry_logger_records_estimated_cost_for_known_model(tmp_path: Path) -> None:
    logger = TelemetryLogger(tmp_path)
    response = LLMResponse(
        text="ok",
        model="gemini-2.5-flash",
        usage=TokenUsage(input_tokens=1_000_000, output_tokens=0, total_tokens=1_000_000),
        latency_ms=10.0,
    )
    event = logger.log_llm_call(response)
    assert event.estimated_cost_usd == 0.3


def test_telemetry_logger_records_compaction_event(tmp_path: Path) -> None:
    logger = TelemetryLogger(tmp_path)
    ev = logger.log_compaction(
        stage=2,
        before_tokens=25_000,
        after_tokens=7_500,
        saved_tokens=17_500,
        context_window=32_000,
        model="gemini-2.5-flash-lite",
        latency_ms=320.0,
        role="worker",
    )
    assert ev.event_type == "compaction"
    assert ev.metadata["saved_tokens"] == 17_500
    assert ev.metadata["stage"] == 2
