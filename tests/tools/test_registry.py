"""Tests for role-based toolsets in agent.tools.registry."""

from pathlib import Path

from agent.config import AgentConfig
from agent.tools.registry import build_toolset


def test_role_toolsets_enforce_permissions(tmp_path: Path) -> None:
    config = AgentConfig(project_root=tmp_path)

    orch = build_toolset("orchestrator", tmp_path, config)
    assert set(orch.names) == {"read_file", "list_files", "search_files"}
    orch_read = next(s for s in orch.specs if s.name == "read_file")
    assert "edit_file" not in orch_read.description
    assert "replace_lines" not in orch_read.description
    out, is_err = orch.execute("write_file", {"path": "a.txt", "content": "hi"})
    assert is_err and "disallowed" in out

    reviewer = build_toolset("reviewer", tmp_path, config)
    assert set(reviewer.names) == {"read_file", "list_files", "search_files", "execute_command"}

    worker = build_toolset("worker", tmp_path, config)
    assert set(worker.names) == {
        "read_file",
        "write_file",
        "edit_file",
        "replace_lines",
        "list_files",
        "search_files",
        "execute_command",
    }
