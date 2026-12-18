"""Tests for agent.tools.safety."""

from pathlib import Path

import pytest

from agent.tools.safety import (
    SafetyError,
    check_command_safety,
    is_excluded_path,
    resolve_safe_path,
    truncate_output,
)


def test_resolve_safe_path_allows_inside_root(tmp_path: Path) -> None:
    resolved = resolve_safe_path(tmp_path, "src/app.py")
    assert resolved == (tmp_path / "src/app.py").resolve()


def test_resolve_safe_path_rejects_traversal(tmp_path: Path) -> None:
    with pytest.raises(SafetyError, match="escapes project root"):
        resolve_safe_path(tmp_path, "../outside.txt")


def test_is_excluded_path_excludes_agent_dir(tmp_path: Path) -> None:
    assert is_excluded_path(tmp_path, tmp_path / ".agent" / "history.jsonl")
    assert not is_excluded_path(tmp_path, tmp_path / "src" / "main.py")


def test_truncate_output_caps_long_strings() -> None:
    short = truncate_output("hello", 10)
    assert short == "hello"

    truncated = truncate_output("a" * 50, 10)
    assert truncated.startswith("aaaaaaaaaa\n...[truncated 40 chars]")


@pytest.mark.parametrize(
    "command",
    ["rm -rf /", "rm -rf ~", "git push origin main", "sudo ls", "git reset --hard"],
)
def test_check_command_safety_blocks_destructive_commands(command: str) -> None:
    with pytest.raises(SafetyError, match="Blocked command"):
        check_command_safety(command)


def test_check_command_safety_allows_normal_commands() -> None:
    check_command_safety("pytest -v")
    check_command_safety("python3 -m unittest")
