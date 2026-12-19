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
