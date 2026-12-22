"""Fast deterministic syntax checks invoked right after file edits."""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
from pathlib import Path

from agent.tools.safety import is_excluded_path
from agent.tools.shell import execute_command
from agent.tools.web_verify import check_web_contracts

JS_EXTENSIONS = {".js", ".mjs", ".cjs"}
AUTO_VERIFY_TIMEOUT = 30


def check_syntax(path: Path) -> str | None:
    """Return a concise syntax error message for supported file types, or None if valid."""
    suffix = path.suffix.lower()
    if suffix == ".py":
        return _check_python(path)
    if suffix == ".json":
        return _check_json(path)
    if suffix in JS_EXTENSIONS:
        return _check_javascript(path)
    return None


def _check_python(path: Path) -> str | None:
    try:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError as exc:
        line = f" on line {exc.lineno}" if exc.lineno else ""
        return f"SyntaxError{line}: {exc.msg}"
    except OSError:
        return None
    return None


def _check_json(path: Path) -> str | None:
    try:
        json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return f"JSONDecodeError on line {exc.lineno}: {exc.msg}"
    except OSError:
        return None
    return None


def _check_javascript(path: Path) -> str | None:
    node = shutil.which("node")
    if not node:
        return None
    try:
        proc = subprocess.run(
            [node, "--check", str(path)],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode == 0:
        return None

    # Browser ES module .js files without "type": "module" fail default CJS check.
    if path.suffix.lower() == ".js" and _is_esm_mode_error(proc.stderr):
        try:
            source = path.read_text(encoding="utf-8")
            esm_proc = subprocess.run(
                [node, "--input-type=module", "--check"],
                input=source,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if esm_proc.returncode == 0:
                return None
            proc = esm_proc
        except (subprocess.TimeoutExpired, OSError):
            return None

    lines = [line.strip() for line in proc.stderr.splitlines() if line.strip()]
    detail = " | ".join(lines[:3])[:220]
    return f"JavaScript SyntaxError: {detail}" if detail else "JavaScript SyntaxError"


def _is_esm_mode_error(stderr: str) -> bool:
    markers = (
        "Cannot use import statement outside a module",
        "Unexpected token 'export'",
        "import.meta",
    )
    return any(marker in stderr for marker in markers)


def run_auto_verify(
    project_root: Path,
    changed_files: list[str],
    *,
    timeout_seconds: int = AUTO_VERIFY_TIMEOUT,
    max_chars: int = 4000,
) -> str:
    """Run deterministic syntax checks and auto-detected non-interactive tests."""
    root = project_root.resolve()
    sections: list[str] = []

    syntax_issues: list[str] = []
    for rel in changed_files:
        target = root / rel
        if target.is_file():
            err = check_syntax(target)
            if err:
                syntax_issues.append(f"- {rel}: {err}")
    if syntax_issues:
        sections.append("Syntax errors:\n" + "\n".join(syntax_issues))
    elif changed_files:
        sections.append(f"Syntax checks: OK ({len(changed_files)} file(s))")

    web_issues = check_web_contracts(root, changed_files=changed_files)
    if web_issues:
        sections.append(
            "Cross-file web contract warnings:\n"
            + "\n".join(f"- {issue}" for issue in web_issues)
        )

    test_cmd = _detect_test_command(root)
    if test_cmd:
        out = execute_command(
            root,
            test_cmd,
            timeout_seconds=min(timeout_seconds, AUTO_VERIFY_TIMEOUT),
            max_chars=max_chars,
        )
        sections.append(f"Test command (`{test_cmd}`):\n{out}")

    return "\n\n".join(sections)


def _detect_test_command(root: Path) -> str | None:
    """Detect a fast non-interactive test command if test files are present."""
    has_py_tests = any(
        not is_excluded_path(root, p)
        and (p.name.startswith("test_") or p.name.endswith("_test.py"))
        for p in root.rglob("*.py")
    )
    if has_py_tests:
        return f'"{sys.executable}" -m pytest -q'

    pkg_json = root / "package.json"
    if pkg_json.is_file():
        try:
            data = json.loads(pkg_json.read_text(encoding="utf-8"))
            test_script = str((data.get("scripts") or {}).get("test") or "").strip()
        except (OSError, json.JSONDecodeError):
            test_script = ""
        if test_script and "no test specified" not in test_script.lower():
            return "CI=true npm test"

    return None
