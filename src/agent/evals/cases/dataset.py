"""Deterministic coding evaluation dataset covering create, fix, refactor, and feature tasks."""

from __future__ import annotations

import sys

from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    """Single predefined coding task with fixture files and deterministic verification."""

    id: str
    name: str
    prompt: str
    fixture_files: dict[str, str] = Field(default_factory=dict)
    verify_command: str


_PYTEST = f'"{sys.executable}" -m pytest -q'

BUILTIN_CASES: list[EvalCase] = [
    EvalCase(
        id="create_module",
        name="Create calculator module with tests",
        prompt=(
            "Create a Python module `calc.py` with functions `add(a, b)`, `sub(a, b)`, "
            "`mul(a, b)`, and `div(a, b)` (raising `ZeroDivisionError` when dividing by zero). "
            "Also write `test_calc.py` covering all four functions including division by zero."
        ),
        fixture_files={},
        verify_command=(
            f'"{sys.executable}" -c "import calc; assert calc.add(2,3)==5; '
            'assert calc.sub(5,2)==3; assert calc.mul(3,4)==12; assert calc.div(8,2)==4" '
            f"&& {_PYTEST}"
        ),
    ),
    EvalCase(
        id="fix_failing_test",
        name="Fix a failing slugify test",
        prompt="Fix the bug in `slugify.py` so all tests in `test_slugify.py` pass.",
        fixture_files={
            "slugify.py": (
                "def slugify(text: str) -> str:\n"
                "    # Bug: does not lowercase or collapse multiple spaces/punctuation\n"
                "    return text.replace(' ', '-')\n"
            ),
            "test_slugify.py": (
                "from slugify import slugify\n\n"
                "def test_basic():\n"
                "    assert slugify('Hello World') == 'hello-world'\n\n"
                "def test_strips_and_collapses():\n"
                "    assert slugify('  Hello,   Agentic!! World  ') == 'hello-agentic-world'\n"
            ),
        },
        verify_command=_PYTEST,
    ),
    EvalCase(
        id="refactor_function",
        name="Refactor stats summary preserving behaviour",
        prompt=(
            "Refactor `summarize(numbers)` in `stats.py` to be cleaner and well-typed "
            "while preserving its exact behaviour and keeping `test_stats.py` passing."
        ),
        fixture_files={
            "stats.py": (
                "def summarize(nums):\n"
                "    if len(nums) == 0:\n"
                "        return {'count': 0, 'min': None, 'max': None, 'avg': None}\n"
                "    s = 0\n"
                "    mn = nums[0]\n"
                "    mx = nums[0]\n"
                "    for n in nums:\n"
                "        s = s + n\n"
                "        if n < mn:\n"
                "            mn = n\n"
                "        if n > mx:\n"
                "            mx = n\n"
                "    return {'count': len(nums), 'min': mn, 'max': mx, 'avg': s / len(nums)}\n"
            ),
            "test_stats.py": (
                "from stats import summarize\n\n"
                "def test_empty():\n"
                "    assert summarize([]) == {'count': 0, 'min': None, 'max': None, 'avg': None}\n\n"
                "def test_numbers():\n"
                "    assert summarize([2, 4, 6]) == {'count': 3, 'min': 2, 'max': 6, 'avg': 4.0}\n"
            ),
        },
        verify_command=_PYTEST,
    ),
    EvalCase(
        id="add_feature",
        name="Implement delete_task feature in TodoStore",
        prompt=(
            "Add a `delete_task(self, task_id: int) -> bool` method to `TodoStore` in "
            "`todo_store.py` that removes the matching task and returns True if found, or "
            "False otherwise. Add unit tests for `delete_task` in `test_todo_store.py`."
        ),
        fixture_files={
            "todo_store.py": (
                "class TodoStore:\n"
                "    def __init__(self) -> None:\n"
                "        self._tasks: dict[int, str] = {}\n"
                "        self._next_id = 1\n\n"
                "    def add_task(self, title: str) -> int:\n"
                "        tid = self._next_id\n"
                "        self._next_id += 1\n"
                "        self._tasks[tid] = title\n"
                "        return tid\n\n"
                "    def list_tasks(self) -> dict[int, str]:\n"
                "        return dict(self._tasks)\n"
            ),
            "test_todo_store.py": (
                "from todo_store import TodoStore\n\n"
                "def test_add_and_list():\n"
                "    store = TodoStore()\n"
                "    tid = store.add_task('Write evals')\n"
                "    assert store.list_tasks() == {tid: 'Write evals'}\n"
            ),
        },
        verify_command=(
            f'"{sys.executable}" -c "from todo_store import TodoStore; s=TodoStore(); '
            "tid=s.add_task('a'); assert s.delete_task(tid) is True; "
            'assert s.delete_task(tid) is False; assert s.list_tasks()=={}" '
            f"&& {_PYTEST}"
        ),
    ),
]


def get_cases(case_ids: list[str] | None = None) -> list[EvalCase]:
    """Return all built-in cases or filter by requested case IDs."""
    if not case_ids:
        return list(BUILTIN_CASES)
    wanted = set(case_ids)
    selected = [c for c in BUILTIN_CASES if c.id in wanted]
    missing = wanted - {c.id for c in selected}
    if missing:
        raise ValueError(f"Unknown eval case ID(s): {', '.join(sorted(missing))}")
    return selected
