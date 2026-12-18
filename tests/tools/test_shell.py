"""Tests for agent.tools.shell."""

from pathlib import Path

import pytest

from agent.tools.safety import SafetyError
from agent.tools.shell import execute_command


def test_execute_command_runs_in_project_root(tmp_path: Path) -> None:
    out = execute_command(tmp_path, "echo hello-world", timeout_seconds=5, max_chars=1000)
    assert "exit_code: 0" in out
    assert "hello-world" in out


def test_execute_command_enforces_timeout(tmp_path: Path) -> None:
    out = execute_command(tmp_path, "sleep 5", timeout_seconds=1, max_chars=1000)
    assert "timed out after 1s" in out


def test_execute_command_blocks_destructive_command(tmp_path: Path) -> None:
    with pytest.raises(SafetyError, match="Blocked command"):
        execute_command(tmp_path, "git push origin main", timeout_seconds=5, max_chars=1000)
