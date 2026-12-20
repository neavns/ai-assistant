"""Centralized safety boundaries for file and shell tools."""

from __future__ import annotations

import re
from pathlib import Path

EXCLUDED_DIRS = {".agent", ".git", ".venv", "node_modules", "__pycache__", ".pytest_cache"}
EXCLUDED_FILES = {".DS_Store", "Thumbs.db"}

_BLOCKED_COMMAND_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+(/|~|\.\.|\*)(?:\s|$)"), "destructive recursive delete"),
    (re.compile(r"\brm\s+-[a-zA-Z]*f[a-zA-Z]*r[a-zA-Z]*\s+(/|~|\.\.|\*)(?:\s|$)"), "destructive recursive delete"),
    (re.compile(r"\bgit\s+push\b"), "external git push"),
    (re.compile(r"\bgit\s+reset\s+--hard\b"), "destructive git reset"),
    (re.compile(r"\bsudo\b"), "privileged sudo execution"),
    (re.compile(r"\b(mkfs|fdisk|shutdown|reboot)\b"), "system-level destructive command"),
    (re.compile(r"\bdd\s+if="), "raw disk write via dd"),
    (re.compile(r":\(\)\s*\{"), "fork bomb pattern"),
)


class SafetyError(ValueError):
    """Raised when a tool call violates a safety boundary."""


def resolve_safe_path(project_root: Path, rel_path: str) -> Path:
    """Resolve a path relative to project_root and reject traversal outside it."""
    root = project_root.resolve()
    candidate = (root / rel_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise SafetyError(
            f"Path '{rel_path}' escapes project root '{root}'."
        ) from exc
    return candidate


def is_excluded_path(project_root: Path, path: Path) -> bool:
    """Return True if path sits inside an excluded directory or is OS junk (.DS_Store)."""
    root = project_root.resolve()
    try:
        rel_parts = path.resolve().relative_to(root).parts
    except ValueError:
        return True
    if any(part in EXCLUDED_DIRS for part in rel_parts):
        return True
    return bool(rel_parts and rel_parts[-1] in EXCLUDED_FILES)


def truncate_output(text: str, max_chars: int) -> str:
    """Truncate large tool outputs while preserving a clear marker."""
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return f"{text[:max_chars]}\n...[truncated {omitted} chars]"


def check_command_safety(command: str) -> None:
    """Reject destructive or external-impact shell commands."""
    for pattern, reason in _BLOCKED_COMMAND_PATTERNS:
        if pattern.search(command):
            raise SafetyError(f"Blocked command ({reason}): {command}")
