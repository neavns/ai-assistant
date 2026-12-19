"""Project-confined file inspection and editing tools."""

from __future__ import annotations

import re
from pathlib import Path

from agent.tools.safety import is_excluded_path, resolve_safe_path, truncate_output

MAX_LIST_ENTRIES = 200
MAX_SEARCH_MATCHES = 100


def read_file(project_root: Path, path: str, *, max_chars: int) -> str:
    """Read a UTF-8 text file inside project_root, truncated to max_chars."""
    target = resolve_safe_path(project_root, path)
    if not target.exists():
        return f"Error: File not found: {path}"
    if not target.is_file():
        return f"Error: Path is not a file: {path}"
    try:
        content = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"Error: File is not valid UTF-8 text: {path}"
    numbered = "\n".join(
        f"{idx}: {line}" for idx, line in enumerate(content.splitlines(), start=1)
    )
    return truncate_output(numbered, max_chars)


def write_file(project_root: Path, path: str, content: str) -> str:
    """Create or overwrite a file inside project_root, creating parent directories."""
    target = resolve_safe_path(project_root, path)
    if target.is_dir():
        return f"Error: Path is a directory: {path}"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    rel = target.relative_to(project_root.resolve())
    return f"Wrote {len(content)} chars to {rel}"


def edit_file(
    project_root: Path,
    path: str,
    old_text: str,
    new_text: str,
) -> str:
    """Replace an exact occurrence of old_text with new_text in an existing file."""
    target = resolve_safe_path(project_root, path)
    if not target.is_file():
        return f"Error: File not found: {path}"
    content = target.read_text(encoding="utf-8")
    count = content.count(old_text)
    if count == 0:
        return f"Error: Target text not found in {path}"
    if count > 1:
        return (
            f"Error: Target text matched {count} times in {path}. "
            "Provide more surrounding context to make it unique."
        )
    updated = content.replace(old_text, new_text, 1)
    target.write_text(updated, encoding="utf-8")
    rel = target.relative_to(project_root.resolve())
    return f"Updated {rel}"


def list_files(project_root: Path, directory: str = ".", *, max_chars: int) -> str:
    """List relative file paths under directory, excluding .agent/ and common junk."""
    root = project_root.resolve()
    base = resolve_safe_path(root, directory)
    if not base.exists():
        return f"Error: Directory not found: {directory}"
    if not base.is_dir():
        return f"Error: Path is not a directory: {directory}"

    entries: list[str] = []
    for item in sorted(base.rglob("*")):
        if is_excluded_path(root, item) or not item.is_file():
            continue
        entries.append(str(item.relative_to(root)))
        if len(entries) >= MAX_LIST_ENTRIES:
            entries.append(f"...[truncated at {MAX_LIST_ENTRIES} files]")
            break
    if not entries:
        return "(no files found)"
    return truncate_output("\n".join(entries), max_chars)


def search_files(
    project_root: Path,
    pattern: str,
    directory: str = ".",
    *,
    max_chars: int,
) -> str:
    """Search text files under directory with a regex pattern."""
    root = project_root.resolve()
    base = resolve_safe_path(root, directory)
    if not base.is_dir():
        return f"Error: Directory not found: {directory}"
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        return f"Error: Invalid regex '{pattern}': {exc}"

    matches: list[str] = []
    for item in sorted(base.rglob("*")):
        if is_excluded_path(root, item) or not item.is_file():
            continue
        _collect_file_matches(root, item, regex, matches)
        if len(matches) >= MAX_SEARCH_MATCHES:
            matches.append(f"...[truncated at {MAX_SEARCH_MATCHES} matches]")
            break
    if not matches:
        return "(no matches found)"
    return truncate_output("\n".join(matches), max_chars)


def _collect_file_matches(
    root: Path,
    file_path: Path,
    regex: re.Pattern[str],
    matches: list[str],
) -> None:
    """Append matching 'relpath:lineno: line' entries for one file."""
    try:
        lines = file_path.read_text(encoding="utf-8").splitlines()
    except (UnicodeDecodeError, OSError):
        return
    rel = file_path.relative_to(root)
    for idx, line in enumerate(lines, start=1):
        if regex.search(line):
            matches.append(f"{rel}:{idx}: {line.strip()}")
            if len(matches) >= MAX_SEARCH_MATCHES:
                return
