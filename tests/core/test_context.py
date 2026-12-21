"""Tests for cache-aware in-loop context deduplication and pruning."""

from __future__ import annotations

from agent.core.context import prune_loop_context
from agent.llm.base import Message, ToolCall, ToolResult


def _turn_pair(call_id: str, name: str, args: dict, output: str) -> list[Message]:
    return [
        Message(role="model", tool_calls=[ToolCall(name=name, args=args, call_id=call_id)]),
        Message(role="user", tool_results=[ToolResult(name=name, output=output, call_id=call_id)]),
    ]


def test_prune_skips_when_below_threshold_to_preserve_kv_cache() -> None:
    msgs = [
        Message(role="user", content="Fix app.py"),
        *_turn_pair("c1", "read_file", {"path": "app.py"}, "1: x = 1"),
        *_turn_pair("c2", "read_file", {"path": "app.py"}, "1: x = 1"),
    ]
    assert prune_loop_context(msgs, char_threshold=10_000) is False
    assert msgs[2].tool_results[0].output == "1: x = 1"


def test_prune_deduplicates_reads_respects_ranges_and_invalidates_on_edit() -> None:
    msgs = [
        Message(role="user", content="Edit app.py"),
        *_turn_pair("c1", "read_file", {"path": "app.py", "start_line": 1, "end_line": 10}, "A" * 100),
        *_turn_pair("c2", "read_file", {"path": "app.py", "start_line": 11, "end_line": 20}, "B" * 100),
        *_turn_pair("c3", "read_file", {"path": "app.py", "start_line": 1, "end_line": 10}, "A2" * 60),
    ]
    assert prune_loop_context(msgs, char_threshold=50) is True
    # Older read of lines 1-10 is stubbed, but lines 11-20 is preserved!
    assert "superseded" in msgs[2].tool_results[0].output
    assert msgs[4].tool_results[0].output == "B" * 100
    assert msgs[6].tool_results[0].output == "A2" * 60

    # Writing app.py invalidates all prior reads of app.py
    msgs.extend(_turn_pair("c4", "edit_file", {"path": "app.py", "old_text": "a", "new_text": "b"}, "Updated app.py"))
    assert prune_loop_context(msgs, char_threshold=50) is True
    assert "superseded" in msgs[4].tool_results[0].output
    assert "superseded" in msgs[6].tool_results[0].output


def test_prune_stubs_stale_bulky_list_files_but_keeps_latest_command() -> None:
    msgs = [
        Message(role="user", content="Explore"),
        *_turn_pair("c1", "list_files", {"directory": "."}, "file.py\n" * 100),
        *_turn_pair("c2", "execute_command", {"command": "pytest"}, "FAILED test_a\n" * 60),
        *_turn_pair("c3", "read_file", {"path": "a.py"}, "1: x = 1"),
        *_turn_pair("c4", "read_file", {"path": "b.py"}, "1: y = 2"),
        *_turn_pair("c5", "read_file", {"path": "c.py"}, "1: z = 3"),
        *_turn_pair("c6", "read_file", {"path": "d.py"}, "1: w = 4"),
    ]
    assert prune_loop_context(msgs, char_threshold=100, stale_after_turns=4) is True
    assert msgs[2].tool_results[0].output == "[pruned older list_files output]"
    # Latest execute_command output is preserved!
    assert "FAILED test_a" in msgs[4].tool_results[0].output


def test_prune_trims_older_bulky_command_output_and_never_mutates_tool_calls() -> None:
    big_log = "Exit code: 1\n" + "\n".join(f"log line {i} " + ("x" * 40) for i in range(40)) + "\nAssertionError: boom"
    msgs = [
        Message(role="user", content="Run tests"),
        *_turn_pair("c1", "execute_command", {"command": "pytest"}, big_log),
        *_turn_pair("c2", "write_file", {"path": "a.py", "content": "x = 1\n" * 50}, "Wrote a.py"),
        *_turn_pair("c3", "execute_command", {"command": "pytest"}, "Exit code: 0\n1 passed"),
    ]
    assert prune_loop_context(msgs, char_threshold=100) is True
    trimmed = msgs[2].tool_results[0].output
    assert trimmed.startswith("Exit code: 1")
    assert "AssertionError: boom" in trimmed
    assert "pruned" in trimmed
    # Assistant tool_calls arguments are NEVER mutated (preserves Gemini thought_signature integrity)
    assert msgs[3].tool_calls[0].args["content"] == "x = 1\n" * 50
