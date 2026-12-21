"""Stage 1 cache-aware in-loop context deduplication and stale tool-output pruning."""

from __future__ import annotations

from collections.abc import Sequence

from agent.llm.base import Message, ToolCall

DEFAULT_PRUNE_CHAR_THRESHOLD = 16_000
STALE_OUTPUT_TURNS = 4
BULKY_OUTPUT_CHARS = 400
BULKY_CMD_CHARS = 600
_WRITE_TOOLS = {"write_file", "edit_file", "replace_lines"}
_STALE_PRUNABLE_TOOLS = {"list_files", "search_files"}


def estimate_chars(messages: Sequence[Message]) -> int:
    """Estimate total character volume across messages and tool outputs."""
    total = 0
    for msg in messages:
        total += len(msg.content)
        for tc in msg.tool_calls:
            total += len(tc.name) + len(str(tc.args))
        for tr in msg.tool_results:
            total += len(tr.output)
    return total


def estimate_tokens(messages: Sequence[Message]) -> int:
    """Rough offline token estimate (~4 chars/token) used when prompt_tokens is absent."""
    return max(1, estimate_chars(messages) // 4)


def prune_loop_context(
    messages: list[Message],
    *,
    char_threshold: int = DEFAULT_PRUNE_CHAR_THRESHOLD,
    stale_after_turns: int = STALE_OUTPUT_TURNS,
) -> bool:
    """Deduplicate superseded reads and prune old bulky tool_results above threshold.

    Mutates ONLY `tool_results` (never assistant `tool_calls` or `thought_signature`).
    Returns True if any tool output was stubbed or shortened.
    """
    if estimate_chars(messages) <= char_threshold:
        return False

    call_args = _index_tool_calls(messages)
    tool_msg_indices = [idx for idx, msg in enumerate(messages) if msg.tool_results]
    if len(tool_msg_indices) < 2:
        return False

    seen_read_keys: set[tuple[str, int | None, int | None]] = set()
    modified_paths: set[str] = set()
    seen_latest_command = False
    changed = False

    # Walk newest -> oldest so newer reads/writes/commands supersede older ones.
    total_tool_turns = len(tool_msg_indices)
    for rev_pos, msg_idx in enumerate(reversed(tool_msg_indices)):
        turn_age = rev_pos  # 0 = newest tool-result turn
        msg = messages[msg_idx]
        for tr in reversed(msg.tool_results):
            args = call_args.get(tr.call_id, {}) if tr.call_id else {}
            path = str(args.get("path") or "")

            if tr.name in _WRITE_TOOLS and path:
                modified_paths.add(path)
                continue

            if tr.name == "read_file" and path:
                key = (path, _as_int(args.get("start_line")), _as_int(args.get("end_line")))
                if path in modified_paths or key in seen_read_keys:
                    stub = f"[superseded by newer read/edit of {path}]"
                    if tr.output != stub:
                        tr.output = stub
                        changed = True
                else:
                    seen_read_keys.add(key)
                continue

            if tr.name == "execute_command":
                if not seen_latest_command:
                    seen_latest_command = True
                    continue
                if turn_age >= 2 and len(tr.output) > BULKY_CMD_CHARS:
                    trimmed = _trim_command_output(tr.output)
                    if trimmed != tr.output:
                        tr.output = trimmed
                        changed = True
                continue

            if (
                tr.name in _STALE_PRUNABLE_TOOLS
                and turn_age >= stale_after_turns
                and total_tool_turns > stale_after_turns
                and len(tr.output) > BULKY_OUTPUT_CHARS
            ):
                stub = f"[pruned older {tr.name} output]"
                if tr.output != stub:
                    tr.output = stub
                    changed = True

    return changed


def _trim_command_output(output: str) -> str:
    """Keep header (exit code) and last 5 non-empty lines of an older bulky command output."""
    lines = [line for line in output.splitlines() if line.strip()]
    if len(lines) <= 6:
        return output
    header = lines[0]
    tail = "\n".join(lines[-5:])
    omitted = len(output) - len(header) - len(tail)
    return f"{header}\n[pruned {max(0, omitted)} chars of older command output]\n{tail}"


def _index_tool_calls(messages: list[Message]) -> dict[str, dict[str, object]]:
    """Map ToolCall.call_id -> args across all model turns."""
    index: dict[str, dict[str, object]] = {}
    for msg in messages:
        for tc in msg.tool_calls:
            if isinstance(tc, ToolCall) and tc.call_id:
                index[tc.call_id] = tc.args
    return index


def _as_int(value: object) -> int | None:
    return value if isinstance(value, int) else None
