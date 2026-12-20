"""Tests for agent.tools.verify instant syntax checking."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from agent.tools.verify import check_syntax


def test_check_syntax_python_valid_and_invalid(tmp_path: Path) -> None:
    ok = tmp_path / "ok.py"
    ok.write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    assert check_syntax(ok) is None

    bad = tmp_path / "bad.py"
    bad.write_text("def broken(:\n    pass\n", encoding="utf-8")
    err = check_syntax(bad)
    assert err is not None
    assert "SyntaxError" in err
    assert "line 1" in err


def test_check_syntax_json_valid_and_invalid(tmp_path: Path) -> None:
    ok = tmp_path / "ok.json"
    ok.write_text('{"a": 1}\n', encoding="utf-8")
    assert check_syntax(ok) is None

    bad = tmp_path / "bad.json"
    bad.write_text('{"a": 1,}\n', encoding="utf-8")
    err = check_syntax(bad)
    assert err is not None
    assert "JSONDecodeError" in err


def test_check_syntax_ignores_unsupported_extension(tmp_path: Path) -> None:
    md = tmp_path / "notes.md"
    md.write_text("# anything {{{", encoding="utf-8")
    assert check_syntax(md) is None


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_check_syntax_javascript_cjs_esm_and_invalid(tmp_path: Path) -> None:
    cjs = tmp_path / "ok.js"
    cjs.write_text("function hi() { return 1; }\n", encoding="utf-8")
    assert check_syntax(cjs) is None

    esm = tmp_path / "module.js"
    esm.write_text("import { x } from './other.js';\nexport const y = x + 1;\n", encoding="utf-8")
    assert check_syntax(esm) is None

    bad = tmp_path / "bad.js"
    bad.write_text("function broken() {\n  return 1;\n}}\n", encoding="utf-8")
    err = check_syntax(bad)
    assert err is not None
    assert "JavaScript SyntaxError" in err
