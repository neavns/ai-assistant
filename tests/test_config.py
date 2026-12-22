"""Tests for agent.config."""

from pathlib import Path

import pytest

from agent.config import DEFAULT_MODEL, AgentConfig


def test_from_env_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    cfg = AgentConfig.from_env(project_root=tmp_path)
    assert cfg.model == DEFAULT_MODEL
    assert cfg.api_key is None
    assert cfg.project_root == tmp_path.resolve()
    assert cfg.agent_dir == tmp_path.resolve() / ".agent"
    assert cfg.history_path == tmp_path.resolve() / ".agent" / "history.jsonl"


def test_from_env_reads_env_and_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AGENT_MODEL", "neon-preview")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")

    cfg = AgentConfig.from_env(project_root=tmp_path)
    assert cfg.model == "neon-preview"
    assert cfg.api_key == "test-key-123"

    overridden = AgentConfig.from_env(project_root=tmp_path, model="custom-model")
    assert overridden.model == "custom-model"


def test_from_env_falls_back_to_google_api_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "google-key-456")

    cfg = AgentConfig.from_env(project_root=tmp_path)
    assert cfg.api_key == "google-key-456"
    assert cfg.max_tool_turns == 25


def test_from_env_reads_max_tool_turns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AGENT_MAX_TOOL_TURNS", "40")
    cfg = AgentConfig.from_env(project_root=tmp_path)
    assert cfg.max_tool_turns == 40


def test_from_env_local_provider_and_base_url(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AGENT_PROVIDER", "local")
    monkeypatch.setenv("AGENT_BASE_URL", "http://192.168.1.50:11434/v1")
    monkeypatch.setenv("AGENT_MODEL", "gemma4:e4b")
    cfg = AgentConfig.from_env(project_root=tmp_path)
    assert cfg.provider == "local"
    assert cfg.base_url == "http://192.168.1.50:11434/v1"
    assert cfg.model == "gemma4:e4b"
    assert cfg.temperature == 0.6


def test_from_env_per_role_overrides_and_hybrid_cost(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from agent.persistence.telemetry import estimate_cost_usd

    monkeypatch.setenv("AGENT_PROVIDER", "genai")
    monkeypatch.setenv("AGENT_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("AGENT_WORKER_PROVIDER", "local")
    monkeypatch.setenv("AGENT_WORKER_MODEL", "qwen2.5-coder:14b")
    monkeypatch.setenv("AGENT_WORKER_TEMPERATURE", "0.1")

    cfg = AgentConfig.from_env(project_root=tmp_path)
    assert cfg.for_role("orchestrator").provider == "genai"
    assert cfg.for_role("orchestrator").model == "gemini-2.5-flash"
    worker_cfg = cfg.for_role("worker")
    assert worker_cfg.provider == "local"
    assert worker_cfg.model == "qwen2.5-coder:14b"
    assert worker_cfg.temperature == 0.1
    assert worker_cfg.base_url is not None

    # Explicit provider overrides global AGENT_PROVIDER for hybrid cost accuracy
    monkeypatch.setenv("AGENT_PROVIDER", "local")
    assert estimate_cost_usd("gemini-2.5-flash", 1_000_000, 0, provider="genai") == 0.3
    assert estimate_cost_usd("qwen2.5-coder:14b", 1_000_000, 0, provider="local") == 0.0


def test_context_window_defaults_and_compaction_role_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AGENT_PROVIDER", "genai")
    monkeypatch.setenv("AGENT_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("AGENT_COMPACTION_MODEL", "gemini-2.5-flash-lite")
    monkeypatch.setenv("AGENT_COMPACTION_CONTEXT_WINDOW", "32768")
    monkeypatch.setenv("AGENT_COMPACTION_THRESHOLD", "0.8")

    cfg = AgentConfig.from_env(project_root=tmp_path)
    assert cfg.raw_context_window == 1_000_000
    assert cfg.effective_context_window == 100_000
    assert cfg.compaction_threshold == 0.8
    comp_cfg = cfg.for_role("compaction")
    assert comp_cfg.model == "gemini-2.5-flash-lite"
    assert comp_cfg.raw_context_window == 32_768

    monkeypatch.setenv("AGENT_PROVIDER", "local")
    monkeypatch.delenv("AGENT_CONTEXT_WINDOW", raising=False)
    monkeypatch.setenv("AGENT_REASONING_EFFORT", "medium")
    monkeypatch.setenv("AGENT_WORKER_REASONING_EFFORT", "low")
    monkeypatch.setenv("AGENT_MAX_THOUGHT_CHARS", "15000")
    local_cfg = AgentConfig.from_env(project_root=tmp_path, provider="local", model="qwen3:14b")
    assert local_cfg.raw_context_window == 128_000
    assert local_cfg.effective_context_window == 100_000
    assert local_cfg.reasoning_effort == "medium"
    assert local_cfg.max_thought_chars == 15_000
    assert local_cfg.for_role("worker").reasoning_effort == "low"
    assert local_cfg.for_role("orchestrator").reasoning_effort == "medium"
