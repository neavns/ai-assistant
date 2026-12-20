"""Tests for agent.tools.snapshot capture, unified diff, and selective rollback."""

from __future__ import annotations

from pathlib import Path

from agent.tools.snapshot import capture_snapshot, compute_diff, restore_snapshot


def test_snapshot_compute_diff_and_restore(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / ".agent").mkdir()
    (tmp_path / ".agent" / "history.jsonl").write_text("{}\n", encoding="utf-8")

    snap = capture_snapshot(tmp_path)

    # Modify existing file, create new file in nested dir, create binary file, mutate .agent/
    (tmp_path / "app.py").write_text("x = 2\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "extra.py").write_text("y = 3\n", encoding="utf-8")
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01\x02")
    (tmp_path / ".agent" / "history.jsonl").write_text('{"new": true}\n', encoding="utf-8")

    diff = compute_diff(snap, tmp_path, max_chars=5000)
    assert not diff.truncated
    assert "app.py" in diff.changed_files
    assert "sub/extra.py" in diff.changed_files
    assert "blob.bin" in diff.changed_files
    assert "-x = 1" in diff.unified_diff
    assert "+x = 2" in diff.unified_diff
    assert ".agent" not in diff.unified_diff

    restore_snapshot(snap, tmp_path)

    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "x = 1\n"
    assert not (tmp_path / "sub" / "extra.py").exists()
    assert not (tmp_path / "sub").exists()
    assert not (tmp_path / "blob.bin").exists()
    # .agent/ must never be touched by rollback
    assert (tmp_path / ".agent" / "history.jsonl").read_text(encoding="utf-8") == '{"new": true}\n'


def test_compute_diff_marks_truncated_when_exceeding_max_chars(tmp_path: Path) -> None:
    snap = capture_snapshot(tmp_path)
    (tmp_path / "big.py").write_text("a = 1\n" * 100, encoding="utf-8")

    diff = compute_diff(snap, tmp_path, max_chars=80)
    assert diff.truncated is True
    assert "[truncated" in diff.unified_diff
