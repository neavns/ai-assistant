"""Tool schemas, dispatch registry, and role-based toolset builder."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from agent.config import AgentConfig
from agent.tools import files as file_tools
from agent.tools import shell as shell_tools
from agent.tools.safety import SafetyError

ToolRole = Literal["orchestrator", "worker", "reviewer"]
ToolHandler = Callable[..., str]


@dataclass(frozen=True)
class ToolSpec:
    """Declarative tool definition exposed to the LLM."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler


class ToolRegistry:
    """Holds a role-scoped set of tools and dispatches calls safely."""

    def __init__(self, specs: list[ToolSpec]) -> None:
        self._tools = {spec.name: spec for spec in specs}

    @property
    def specs(self) -> list[ToolSpec]:
        """Ordered list of available tool specifications."""
        return list(self._tools.values())

    @property
    def names(self) -> list[str]:
        """Names of tools registered in this toolset."""
        return list(self._tools.keys())

    def execute(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        """Execute a registered tool and return (output, is_error)."""
        spec = self._tools.get(name)
        if spec is None:
            return f"Error: Unknown or disallowed tool '{name}'.", True
        try:
            output = spec.handler(**args)
        except (SafetyError, TypeError, ValueError, OSError) as exc:
            return f"Error: {exc}", True
        is_error = output.startswith("Error:")
        return output, is_error


def build_toolset(
    role: ToolRole,
    project_root: Path,
    config: AgentConfig,
) -> ToolRegistry:
    """Build the role-enforced ToolRegistry per agents.md."""
    read_only = _build_read_only_specs(
        project_root, config, include_edit_hint=(role == "worker")
    )
    if role == "orchestrator":
        return ToolRegistry(read_only)

    shell_spec = _build_shell_spec(project_root, config)
    if role == "reviewer":
        return ToolRegistry([*read_only, shell_spec])

    write_specs = _build_write_specs(project_root)
    return ToolRegistry([*read_only, *write_specs, shell_spec])


def _build_read_only_specs(
    project_root: Path,
    config: AgentConfig,
    *,
    include_edit_hint: bool = False,
) -> list[ToolSpec]:
    max_chars = config.max_output_chars
    read_desc = (
        "Read a text file relative to project root with line numbers (`1: ...`). "
        "Optionally specify 1-indexed inclusive `start_line` and `end_line`."
    )
    if include_edit_hint:
        read_desc += (
            " Do not include the line-number prefixes when calling `edit_file` or `replace_lines`."
        )
    return [
        ToolSpec(
            name="read_file",
            description=read_desc,
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path."},
                    "start_line": {
                        "type": "integer",
                        "description": "Optional 1-indexed start line (inclusive).",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Optional 1-indexed end line (inclusive).",
                    },
                },
                "required": ["path"],
            },
            handler=lambda path, start_line=None, end_line=None: file_tools.read_file(
                project_root,
                path,
                max_chars=max_chars,
                start_line=start_line,
                end_line=end_line,
            ),
        ),
        ToolSpec(
            name="list_files",
            description="List files under a project directory (excludes .agent/ and .git/).",
            parameters={
                "type": "object",
                "properties": {
                    "directory": {"type": "string", "description": "Relative directory path (default '.')."}
                },
            },
            handler=lambda directory=".": file_tools.list_files(
                project_root, directory, max_chars=max_chars
            ),
        ),
        ToolSpec(
            name="search_files",
            description="Search project text files using a regular expression.",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern to search for."},
                    "directory": {"type": "string", "description": "Relative directory path (default '.')."},
                },
                "required": ["pattern"],
            },
            handler=lambda pattern, directory=".": file_tools.search_files(
                project_root, pattern, directory, max_chars=max_chars
            ),
        ),
    ]


def _build_write_specs(project_root: Path) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="write_file",
            description="Create a new file or overwrite an existing file inside the project.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path."},
                    "content": {"type": "string", "description": "Full UTF-8 file contents."},
                },
                "required": ["path", "content"],
            },
            handler=lambda path, content: file_tools.write_file(project_root, path, content),
        ),
        ToolSpec(
            name="edit_file",
            description="Replace a single exact text block in an existing file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path."},
                    "old_text": {"type": "string", "description": "Exact existing text to replace."},
                    "new_text": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_text", "new_text"],
            },
            handler=lambda path, old_text, new_text: file_tools.edit_file(
                project_root, path, old_text, new_text
            ),
        ),
        ToolSpec(
            name="replace_lines",
            description=(
                "Replace a 1-indexed inclusive line range (`start_line`..`end_line`) in an "
                "existing file with `new_text` (pass empty string to delete lines)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path."},
                    "start_line": {"type": "integer", "description": "1-indexed first line to replace."},
                    "end_line": {"type": "integer", "description": "1-indexed last line to replace (inclusive)."},
                    "new_text": {"type": "string", "description": "Replacement lines without line-number prefixes."},
                },
                "required": ["path", "start_line", "end_line", "new_text"],
            },
            handler=lambda path, start_line, end_line, new_text: file_tools.replace_lines(
                project_root, path, start_line, end_line, new_text
            ),
        ),
    ]


def _build_shell_spec(project_root: Path, config: AgentConfig) -> ToolSpec:
    return ToolSpec(
        name="execute_command",
        description="Execute a shell command inside the project root (tests, builds, linters).",
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to run."},
            },
            "required": ["command"],
        },
        handler=lambda command: shell_tools.execute_command(
            project_root,
            command,
            timeout_seconds=config.command_timeout_seconds,
            max_chars=config.max_output_chars,
        ),
    )
