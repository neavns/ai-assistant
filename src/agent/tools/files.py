"""Project-confined file inspection and editing tools."""

from __future__ import annotations

import difflib
import re
from pathlib import Path

from agent.tools.safety import is_excluded_path, resolve_safe_path, truncate_output
from agent.tools.verify import check_syntax

MAX_LIST_ENTRIES = 200
MAX_SEARCH_MATCHES = 100


def read_file(
    project_root: Path,
    path: str,
    *,
    max_chars: int,
    start_line: int | None = None,
    end_line: int | None = None,
) -> str:
    """Read a UTF-8 text file (or 1-indexed inclusive line range) inside project_root."""
    target = resolve_safe_path(project_root, path)
    if not target.exists():
        return f"Error: File not found: {path}"
    if not target.is_file():
        return f"Error: Path is not a file: {path}"
    try:
        content = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"Error: File is not valid UTF-8 text: {path}"

    lines = content.splitlines()
    start = 1 if start_line is None else start_line
    end = len(lines) if end_line is None else end_line
    if start < 1:
        return f"Error: start_line must be >= 1 (got {start})."
    if end_line is not None and end < start:
        return f"Error: end_line ({end}) must be >= start_line ({start})."
    selected = lines[start - 1 : end]
    numbered = "\n".join(
        f"{idx}: {line}" for idx, line in enumerate(selected, start=start)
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
    return _with_syntax_check(f"Wrote {len(content)} chars to {rel}", target)


def edit_file(
    project_root: Path,
    path: str,
    old_text: str,
    new_text: str,
) -> str:
    """Replace an exact occurrence of old_text with new_text in an existing file."""
    if not isinstance(old_text, str) or not old_text:
        return "Error: 'old_text' must be a non-empty string."
    if not isinstance(new_text, str):
        return "Error: 'new_text' must be a string."
    target = resolve_safe_path(project_root, path)
    if not target.is_file():
        return f"Error: File not found: {path}"
    content = target.read_text(encoding="utf-8")
    count = content.count(old_text)
    if count == 0:
        return _edit_not_found_hint(path, content, old_text)
    if count > 1:
        return (
            f"Error: Target text matched {count} times in {path}. "
            "Provide more surrounding context to make it unique."
        )
    updated = content.replace(old_text, new_text, 1)
    target.write_text(updated, encoding="utf-8")
    rel = target.relative_to(project_root.resolve())
    return _with_syntax_check(f"Updated {rel}", target)


def replace_lines(
    project_root: Path,
    path: str,
    start_line: int,
    end_line: int,
    new_text: str,
) -> str:
    """Replace a 1-indexed inclusive line range in an existing file and show a snippet."""
    target = resolve_safe_path(project_root, path)
    if not target.is_file():
        return f"Error: File not found: {path}"
    content = target.read_text(encoding="utf-8")
    lines = content.splitlines()
    if start_line < 1 or end_line < start_line or start_line > max(len(lines), 1) or end_line > len(lines):
        return (
            f"Error: Invalid line range {start_line}-{end_line} for {path} "
            f"(file has {len(lines)} line(s))."
        )

    replacement = new_text.splitlines() if new_text else []
    updated_lines = [*lines[: start_line - 1], *replacement, *lines[end_line:]]
    trailing = "\n" if (content.endswith("\n") or updated_lines) else ""
    target.write_text("\n".join(updated_lines) + trailing, encoding="utf-8")

    rel = target.relative_to(project_root.resolve())
    header = _with_syntax_check(f"Updated {rel} (lines {start_line}-{end_line})", target)
    snippet = _format_context_snippet(updated_lines, start_line, start_line + max(len(replacement) - 1, 0))
    return f"{header}\n{snippet}" if snippet else header


def _format_context_snippet(lines: list[str], start_line: int, end_line: int, pad: int = 3) -> str:
    """Return a compact line-numbered window around an edited range."""
    if not lines:
        return ""
    lo = max(1, start_line - pad)
    hi = min(len(lines), end_line + pad)
    return "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(lo, hi + 1))


def _edit_not_found_hint(path: str, content: str, old_text: str) -> str:
    """Build a helpful error message with closest line matches when edit_file fails."""
    hints: list[str] = [f"Error: Target text not found in {path}."]
    old_lines = [line for line in old_text.splitlines() if line.strip()]
    if old_lines and any(re.match(r"^\s*\d+:\s", line) for line in old_lines):
        hints.append("Hint: Do not include line-number prefixes (like '12: ') from read_file.")

    file_lines = content.splitlines()
    if old_lines and file_lines:
        needle = old_lines[0].strip()
        stripped_map: dict[str, list[int]] = {}
        for idx, line in enumerate(file_lines, start=1):
            stripped_map.setdefault(line.strip(), []).append(idx)
        matches = difflib.get_close_matches(needle, list(stripped_map.keys()), n=3, cutoff=0.5)
        if matches:
            rendered = [
                f"{stripped_map[m][0]}: {file_lines[stripped_map[m][0] - 1]}" for m in matches
            ]
            hints.append("Closest lines:\n" + "\n".join(rendered))
    return "\n".join(hints)


def _with_syntax_check(message: str, target: Path) -> str:
    """Append an immediate syntax warning when a supported file fails syntax verification."""
    syntax_err = check_syntax(target)
    if syntax_err:
        return f"{message} — WARNING: {syntax_err}"
    return message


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
