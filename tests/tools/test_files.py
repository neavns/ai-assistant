"""Tests for agent.tools.files."""

from pathlib import Path

import pytest

from agent.tools.files import edit_file, list_files, read_file, search_files, write_file
from agent.tools.safety import SafetyError


def test_write_and_read_file(tmp_path: Path) -> None:
    msg = write_file(tmp_path, "pkg/hello.py", "print('hi')\n")
    assert "Wrote" in msg
    assert read_file(tmp_path, "pkg/hello.py", max_chars=1000) == "1: print('hi')"


def test_read_file_truncates_large_files(tmp_path: Path) -> None:
    write_file(tmp_path, "big.txt", "x" * 100)
    out = read_file(tmp_path, "big.txt", max_chars=20)
    assert "[truncated 83 chars]" in out


def test_edit_file_replaces_unique_target(tmp_path: Path) -> None:
    write_file(tmp_path, "app.py", "def greet():\n    return 'old'\n")
    res = edit_file(tmp_path, "app.py", "return 'old'", "return 'new'")
    assert res == "Updated app.py"
    assert "return 'new'" in read_file(tmp_path, "app.py", max_chars=500)


def test_edit_file_rejects_ambiguous_or_missing_target(tmp_path: Path) -> None:
    write_file(tmp_path, "dup.py", "x = 1\nx = 1\n")
    assert "matched 2 times" in edit_file(tmp_path, "dup.py", "x = 1", "x = 2")
    assert "not found" in edit_file(tmp_path, "dup.py", "missing", "x = 2")


def test_list_and_search_files_exclude_agent_dir(tmp_path: Path) -> None:
    write_file(tmp_path, "src/app.py", "def target_fn():\n    pass\n")
    write_file(tmp_path, ".agent/history.jsonl", "target_fn secret\n")

    listed = list_files(tmp_path, ".", max_chars=1000)
    assert "src/app.py" in listed
    assert ".agent" not in listed

    found = search_files(tmp_path, "target_fn", ".", max_chars=1000)
    assert "src/app.py:1: def target_fn():" in found
    assert ".agent" not in found


def test_file_tools_block_path_traversal(tmp_path: Path) -> None:
    with pytest.raises(SafetyError):
        write_file(tmp_path, "../escape.txt", "nope")
