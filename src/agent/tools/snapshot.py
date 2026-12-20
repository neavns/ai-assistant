"""In-memory project snapshots for unified diffs and selective task rollback."""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path

from agent.tools.safety import is_excluded_path, truncate_output

MAX_SNAPSHOT_FILE_BYTES = 512 * 1024
MAX_SNAPSHOT_FILES = 500


@dataclass(frozen=True)
class ProjectSnapshot:
    """Point-in-time snapshot of non-excluded project text files and paths."""

    root: Path
    text_files: dict[str, str]
    all_paths: frozenset[str]
    all_dirs: frozenset[str]


@dataclass(frozen=True)
class DiffSummary:
    """Unified diff and changed/deleted file list computed against a snapshot."""

    unified_diff: str
    changed_files: list[str]
    deleted_files: list[str]
    truncated: bool = False


def capture_snapshot(project_root: Path) -> ProjectSnapshot:
    """Capture text contents (up to size/count caps) and all non-excluded paths."""
    root = project_root.resolve()
    text_files: dict[str, str] = {}
    all_paths: set[str] = set()
    all_dirs: set[str] = set()

    if not root.exists():
        return ProjectSnapshot(root=root, text_files={}, all_paths=frozenset(), all_dirs=frozenset())

    for item in sorted(root.rglob("*")):
        if is_excluded_path(root, item):
            continue
        rel = item.relative_to(root).as_posix()
        if item.is_dir():
            all_dirs.add(rel)
            continue
        if not item.is_file():
            continue
        all_paths.add(rel)
        if len(text_files) >= MAX_SNAPSHOT_FILES:
            continue
        text = _read_text_if_eligible(item)
        if text is not None:
            text_files[rel] = text

    return ProjectSnapshot(
        root=root,
        text_files=text_files,
        all_paths=frozenset(all_paths),
        all_dirs=frozenset(all_dirs),
    )


def compute_diff(
    before: ProjectSnapshot,
    project_root: Path,
    *,
    max_chars: int,
) -> DiffSummary:
    """Compute unified diffs for created, modified, and deleted files since snapshot."""
    after = capture_snapshot(project_root)
    changed_files: list[str] = []
    deleted_files: list[str] = []
    chunks: list[str] = []

    all_keys = sorted(before.all_paths | after.all_paths)
    for rel in all_keys:
        in_before = rel in before.all_paths
        in_after = rel in after.all_paths
        if in_before and not in_after:
            deleted_files.append(rel)
            old_text = before.text_files.get(rel)
            if old_text is not None:
                chunks.append(_unified_diff(rel, old_text, ""))
            else:
                chunks.append(f"[deleted binary/large file: {rel}]")
        elif not in_before and in_after:
            changed_files.append(rel)
            new_text = after.text_files.get(rel)
            if new_text is not None:
                chunks.append(_unified_diff(rel, "", new_text))
            else:
                chunks.append(f"[created binary/large file: {rel}]")
        else:
            old_text = before.text_files.get(rel)
            new_text = after.text_files.get(rel)
            if old_text != new_text:
                changed_files.append(rel)
                if old_text is not None and new_text is not None:
                    chunks.append(_unified_diff(rel, old_text, new_text))
                else:
                    chunks.append(f"[modified binary/large file: {rel}]")

    raw_diff = "\n".join(c for c in chunks if c) or "(no file changes)"
    truncated = len(raw_diff) > max_chars
    return DiffSummary(
        unified_diff=truncate_output(raw_diff, max_chars),
        changed_files=changed_files,
        deleted_files=deleted_files,
        truncated=truncated,
    )


def restore_snapshot(before: ProjectSnapshot, project_root: Path) -> list[str]:
    """Restore modified/deleted text files and remove newly created files and empty dirs."""
    root = project_root.resolve()
    actions: list[str] = []
    current = capture_snapshot(root)

    # Remove newly created non-excluded files
    for rel in sorted(current.all_paths - before.all_paths):
        target = root / rel
        if target.is_file() and not is_excluded_path(root, target):
            target.unlink()
            actions.append(f"removed {rel}")

    # Restore modified or deleted text files
    for rel, old_content in sorted(before.text_files.items()):
        target = root / rel
        if is_excluded_path(root, target):
            continue
        if not target.exists() or current.text_files.get(rel) != old_content:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(old_content, encoding="utf-8")
            actions.append(f"restored {rel}")

    # Prune newly created empty directories (deepest first)
    new_dirs = sorted(current.all_dirs - before.all_dirs, key=lambda p: p.count("/"), reverse=True)
    for rel in new_dirs:
        target = root / rel
        if target.is_dir() and not is_excluded_path(root, target):
            try:
                target.rmdir()
            except OSError:
                pass

    return actions


def _read_text_if_eligible(path: Path) -> str | None:
    try:
        if path.stat().st_size > MAX_SNAPSHOT_FILE_BYTES:
            return None
        raw = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in raw:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _unified_diff(rel: str, before: str, after: str) -> str:
    diff_lines = difflib.unified_diff(
        before.splitlines(keepends=True),
        after.splitlines(keepends=True),
        fromfile=f"a/{rel}",
        tofile=f"b/{rel}",
    )
    return "".join(diff_lines).rstrip()
