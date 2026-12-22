"""Tests for agent.tools.files."""

from pathlib import Path

import pytest

from agent.tools.files import (
    edit_file,
    list_files,
    read_file,
    replace_lines,
    search_files,
    write_file,
)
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


def test_write_and_edit_report_syntax_warnings(tmp_path: Path) -> None:
    msg = write_file(tmp_path, "broken.py", "def bad(:\n    pass\n")
    assert "WARNING: SyntaxError" in msg

    write_file(tmp_path, "good.py", "x = 1\n")
    edit_msg = edit_file(tmp_path, "good.py", "x = 1", "x = (")
    assert "WARNING: SyntaxError" in edit_msg


def test_read_file_line_range_and_replace_lines(tmp_path: Path) -> None:
    write_file(tmp_path, "sample.py", "a = 1\nb = 2\nc = 3\nd = 4\ne = 5\n")
    sliced = read_file(tmp_path, "sample.py", max_chars=1000, start_line=2, end_line=4)
    assert sliced == "2: b = 2\n3: c = 3\n4: d = 4"

    res = replace_lines(tmp_path, "sample.py", 2, 3, "b = 20\nc = 30\nc2 = 35")
    assert "Updated sample.py (lines 2-3)" in res
    assert "4: c2 = 35" in res
    assert (tmp_path / "sample.py").read_text(encoding="utf-8") == (
        "a = 1\nb = 20\nc = 30\nc2 = 35\nd = 4\ne = 5\n"
    )

    err = replace_lines(tmp_path, "sample.py", 99, 100, "x = 1")
    assert err.startswith("Error: Invalid line range")


def test_edit_file_hints_closest_line_and_line_number_prefix(tmp_path: Path) -> None:
    write_file(tmp_path, "app.py", "def compute_total(items):\n    return sum(items)\n")
    miss = edit_file(tmp_path, "app.py", "def compute_totl(items):", "def compute_total(items):")
    assert "Closest lines:" in miss
    assert "1: def compute_total(items):" in miss

    prefixed = edit_file(tmp_path, "app.py", "1: def compute_total(items):", "pass")
    assert "Do not include line-number prefixes" in prefixed


def test_edit_file_validates_non_empty_old_text_and_string_new_text(tmp_path: Path) -> None:
    write_file(tmp_path, "app.py", "x = 1\n")
    err1 = edit_file(tmp_path, "app.py", None, "x = 2\n")  # type: ignore[arg-type]
    assert err1 == "Error: 'old_text' must be a non-empty string."
    err2 = edit_file(tmp_path, "app.py", "x = 1\n", None)  # type: ignore[arg-type]
    assert err2 == "Error: 'new_text' must be a string."
