"""Extended deterministic evaluation cases (multi-file, bugfix, JS ESM, follow-ups)."""

from __future__ import annotations

import sys

from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    """Single predefined coding task (single- or multi-turn) with deterministic verification."""

    id: str
    name: str
    prompt: str
    follow_up_prompts: list[str] = Field(default_factory=list)
    fixture_files: dict[str, str] = Field(default_factory=dict)
    verify_command: str

    @property
    def all_prompts(self) -> list[str]:
        return [self.prompt, *self.follow_up_prompts]


_PYTEST = f'"{sys.executable}" -m pytest -q'

EXTENDED_CASES: list[EvalCase] = [
    EvalCase(
        id="multi_file_python_pkg",
        name="Create multi-file inventory package with tests",
        prompt=(
            "Create a package `inventory/` with `__init__.py`, `models.py` (dataclass `Item(sku: str, qty: int)`), "
            "and `service.py` (`Inventory` with `add(sku, qty)`, `remove(sku, qty)` raising `ValueError` if "
            "insufficient stock, and `quantity(sku) -> int`). Add `test_inventory.py` covering all operations."
        ),
        fixture_files={},
        verify_command=(
            f'"{sys.executable}" -c "from inventory.service import Inventory; inv=Inventory(); '
            "inv.add('A', 5); inv.remove('A', 2); assert inv.quantity('A') == 3\" "
            f"&& {_PYTEST}"
        ),
    ),
    EvalCase(
        id="bugfix_duration_parser",
        name="Fix edge cases in duration parser",
        prompt="Fix all bugs in `duration.py` so every test in `test_duration.py` passes.",
        fixture_files={
            "duration.py": (
                "def parse_seconds(spec: str) -> int:\n"
                "    # Bug: only handles single 'Ns' token, ignores 'm'/'h' and combined forms\n"
                "    return int(spec.rstrip('s'))\n"
            ),
            "test_duration.py": (
                "import pytest\n"
                "from duration import parse_seconds\n\n"
                "def test_units():\n"
                "    assert parse_seconds('30s') == 30\n"
                "    assert parse_seconds('2m') == 120\n"
                "    assert parse_seconds('1h30m10s') == 5410\n\n"
                "def test_invalid():\n"
                "    with pytest.raises(ValueError):\n"
                "        parse_seconds('abc')\n"
            ),
        },
        verify_command=_PYTEST,
    ),
    EvalCase(
        id="bugfix_lru_cache",
        name="Fix eviction order in MiniLRU cache",
        prompt="Fix the LRU eviction bug in `cache.py` so all tests in `test_cache.py` pass.",
        fixture_files={
            "cache.py": (
                "class MiniLRU:\n"
                "    def __init__(self, capacity: int) -> None:\n"
                "        self._cap = capacity\n"
                "        self._data: dict[str, object] = {}\n\n"
                "    def get(self, key: str) -> object | None:\n"
                "        return self._data.get(key)\n\n"
                "    def put(self, key: str, value: object) -> None:\n"
                "        self._data[key] = value\n"
                "        if len(self._data) > self._cap:\n"
                "            oldest = next(iter(self._data))\n"
                "            del self._data[oldest]\n"
            ),
            "test_cache.py": (
                "from cache import MiniLRU\n\n"
                "def test_get_refreshes_recency():\n"
                "    c = MiniLRU(2)\n"
                "    c.put('a', 1)\n"
                "    c.put('b', 2)\n"
                "    assert c.get('a') == 1\n"
                "    c.put('c', 3)\n"
                "    assert c.get('b') is None\n"
                "    assert c.get('a') == 1\n"
                "    assert c.get('c') == 3\n"
            ),
        },
        verify_command=_PYTEST,
    ),
    EvalCase(
        id="refactor_report_helpers",
        name="Refactor report formatter preserving output",
        prompt=(
            "Refactor `report.py` to remove duplicated formatting logic and add type annotations "
            "while keeping `test_report.py` passing."
        ),
        fixture_files={
            "report.py": (
                "def render_report(rows):\n"
                "    out = []\n"
                "    for r in rows:\n"
                "        name = str(r['name']).strip().title()\n"
                "        val = round(float(r['score']), 2)\n"
                "        out.append(name + ': ' + f'{val:.2f}')\n"
                "    return '\\n'.join(out)\n"
            ),
            "test_report.py": (
                "from report import render_report\n\n"
                "def test_render():\n"
                "    rows = [{'name': ' alice ', 'score': 9.5}, {'name': 'bob', 'score': 8}]\n"
                "    assert render_report(rows) == 'Alice: 9.50\\nBob: 8.00'\n"
            ),
        },
        verify_command=_PYTEST,
    ),
    EvalCase(
        id="js_esm_module",
        name="Create vanilla JS ES module with clamp and mean",
        prompt=(
            "Create a vanilla JavaScript ES module `mathUtils.js` exporting `clamp(val, min, max)` "
            "and `mean(numbers)` (returning `0` for an empty array)."
        ),
        fixture_files={},
        verify_command=(
            'node --input-type=module -e "'
            "import { clamp, mean } from './mathUtils.js'; "
            "if (clamp(15, 0, 10) !== 10 || clamp(-2, 0, 10) !== 0 || mean([2, 4, 6]) !== 4 || mean([]) !== 0) process.exit(1);"
            '"'
        ),
    ),
    EvalCase(
        id="js_syntax_bugfix",
        name="Fix JS syntax error and off-by-one bug",
        prompt=(
            "Fix the syntax error and logic bug in `counter.js` so `createCounter(start)` returns "
            "an object with `inc()`, `dec()`, and `value()` starting at `start` (default 0)."
        ),
        fixture_files={
            "counter.js": (
                "export function createCounter(start = 0) {\n"
                "  let n = start + 1;\n"
                "  return {\n"
                "    inc() { n += 1; return n; },\n"
                "    dec() { n -= 1; return n; },\n"
                "    value() { return n; },\n"
                "  };\n"
                "}}\n"
            ),
        },
        verify_command=(
            'node --input-type=module -e "'
            "import { createCounter } from './counter.js'; "
            "const c = createCounter(5); "
            "if (c.value() !== 5 || c.inc() !== 6 || c.dec() !== 5) process.exit(1);"
            '"'
        ),
    ),
    EvalCase(
        id="follow_up_add_filter",
        name="Multi-turn: create NoteStore then add search & delete",
        prompt=(
            "Create `notes.py` with class `NoteStore` supporting `add(text: str) -> int` "
            "and `list_all() -> dict[int, str]`, plus unit tests in `test_notes.py`."
        ),
        follow_up_prompts=[
            "Now add `search(query: str) -> list[str]` (case-insensitive substring match) and "
            "`delete(note_id: int) -> bool` to `NoteStore` in `notes.py`, and add tests for both."
        ],
        fixture_files={},
        verify_command=(
            f'"{sys.executable}" -c "from notes import NoteStore; s=NoteStore(); '
            "n1=s.add('Buy Milk'); n2=s.add('Read book'); "
            "assert s.search('milk') == ['Buy Milk']; "
            "assert s.delete(n1) is True; assert s.delete(n1) is False\" "
            f"&& {_PYTEST}"
        ),
    ),
    EvalCase(
        id="follow_up_modify_existing",
        name="Multi-turn: extend existing formatter with alignment",
        prompt=(
            "Add a `format_kv(pairs: list[tuple[str, str]]) -> str` function to `formatter.py` "
            "that formats each `(k, v)` as `'k = v'` joined by newlines, with tests in `test_formatter.py`."
        ),
        follow_up_prompts=[
            "Update `format_kv` in `formatter.py` to accept an optional `align: bool = False` parameter "
            "that right-pads keys to the longest key width when `align=True`, without breaking existing calls."
        ],
        fixture_files={
            "formatter.py": "def title_line(text: str) -> str:\n    return text.strip().upper()\n",
            "test_formatter.py": (
                "from formatter import title_line\n\n"
                "def test_title():\n"
                "    assert title_line(' hi ') == 'HI'\n"
            ),
        },
        verify_command=(
            f'"{sys.executable}" -c "from formatter import format_kv; '
            "assert format_kv([('a','1'),('long','2')]) == 'a = 1\\nlong = 2'; "
            "assert format_kv([('a','1'),('long','2')], align=True) == 'a    = 1\\nlong = 2'\" "
            f"&& {_PYTEST}"
        ),
    ),
]
