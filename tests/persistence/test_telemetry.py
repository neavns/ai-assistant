"""Tests for agent.persistence.telemetry."""

import json
from pathlib import Path

from agent.llm.base import LLMResponse, TokenUsage
from agent.persistence.telemetry import TelemetryLogger, ensure_agent_dir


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
