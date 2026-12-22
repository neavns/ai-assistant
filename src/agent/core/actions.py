"""Deterministic ActionLedger and oscillation/thrashing detection for tool loops."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from agent.tools.safety import SafetyError, resolve_safe_path

WRITE_TOOLS = {"write_file", "edit_file", "replace_lines"}
READ_ONLY_TOOLS = {"read_file", "list_files", "search_files"}
REPEAT_CALL_THRESHOLD = 2
RECENT_SIG_WINDOW = 8
CMD_THRASH_WARN_COUNT = 3
CMD_THRASH_ABORT_COUNT = 4
OSCILLATION_ABORT_COUNT = 2
READ_STALL_WARN_TURNS = 6
READ_STALL_ABORT_TURNS = 9
REWRITE_WARN_COUNT = 4
REWRITE_ABORT_COUNT = 5
_TIMING_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:ms|s|sec|seconds)\b")
_FAILURE_MARKER_RE = re.compile(
    r"(?:^|\n)\s*(?:✗|✘|FAIL(?:ED)?\b|(?:Assertion|Type|Reference|Syntax|Runtime)?Error:)"
)


class ActionEntry(BaseModel):
    """Compact deterministic record of a single tool invocation."""

    turn: int
    tool: str
    target: str = ""
    status: str = "ok"
    file_hash: str | None = None
    command_sig: str | None = None
    reverted_to_turn: int | None = None


@dataclass(frozen=True)
class ActionFeedback:
    """Loop-health feedback produced after recording one tool action."""

    warning: str = ""
    should_abort: bool = False
    abort_reason: str = ""


class ActionLedger:
    """Tracks tool actions, file state hashes, and command failure cycles in Python."""

    def __init__(self, project_root: Path | None = None) -> None:
        self._root = project_root.resolve() if project_root is not None else None
        self.entries: list[ActionEntry] = []
        self._recent_sigs: list[tuple[str, str]] = []
        self._file_history: dict[str, list[tuple[int, str]]] = {}
        self._initial_reverts: dict[str, int] = {}
        self._oscillation_count = 0
        self._last_cmd_fail_sig: str | None = None
        self._consecutive_cmd_fails = 0
        self._consecutive_read_turns = 0
        self._last_read_turn = -1
        self._full_rewrites: dict[str, int] = {}

    def capture_initial_state(self, tool_name: str, args: dict[str, Any]) -> None:
        """Record pre-edit hash (turn 0) the first time a file is about to be modified."""
        if tool_name not in WRITE_TOOLS or self._root is None:
            return
        rel_path = _normalize_path(args.get("path"))
        if not rel_path or rel_path in self._file_history:
            return
        file_hash = _hash_project_file(self._root, rel_path)
        if file_hash is not None:
            self._file_history[rel_path] = [(0, file_hash)]

    def record(
        self,
        *,
        turn: int,
        tool_name: str,
        args: dict[str, Any],
        output: str,
        is_error: bool,
    ) -> tuple[ActionEntry, ActionFeedback]:
        """Record a completed tool call and return any loop warning or abort decision."""
        target = _extract_target(tool_name, args)
        status = (
            "error"
            if is_error
            else ("syntax_warning" if "— WARNING:" in output else "ok")
        )
        file_hash: str | None = None
        command_sig: str | None = None
        reverted_to_turn: int | None = None
        warnings: list[str] = []
        abort_reason = ""

        # 1. Exact repeat (A->A) and 2-step ping-pong (A->B->A->B)
        sig = (tool_name, json.dumps(args, sort_keys=True, default=str))
        self._recent_sigs.append(sig)
        if len(self._recent_sigs) > RECENT_SIG_WINDOW:
            del self._recent_sigs[:-RECENT_SIG_WINDOW]
        sig_warning = _detect_sig_loop(tool_name, self._recent_sigs)
        if sig_warning:
            warnings.append(sig_warning)

        # 2. File-state content hash tracking (do -> undo -> redo detection)
        if tool_name in WRITE_TOOLS and not is_error and self._root is not None and target:
            file_hash = _hash_project_file(self._root, target)
            if file_hash is not None:
                reverted_to_turn, osc_warn, osc_abort = self._check_file_oscillation(
                    target, turn, file_hash
                )
                if osc_warn:
                    warnings.append(osc_warn)
                if osc_abort:
                    abort_reason = osc_abort

        # 3. Repeated identical command failure detection
        if tool_name == "execute_command":
            command_sig, cmd_warn, cmd_abort = self._check_command_thrash(
                target, output, is_error
            )
            if cmd_warn:
                warnings.append(cmd_warn)
            if cmd_abort and not abort_reason:
                abort_reason = cmd_abort

        # 4. Read-only exploration spin & repeated full-file rewrite thrash
        stall_warn, stall_abort = self._check_stall_and_rewrites(tool_name, target, turn, is_error)
        if stall_warn:
            warnings.append(stall_warn)
        if stall_abort and not abort_reason:
            abort_reason = stall_abort

        entry = ActionEntry(
            turn=turn,
            tool=tool_name,
            target=target,
            status=status,
            file_hash=file_hash,
            command_sig=command_sig,
            reverted_to_turn=reverted_to_turn,
        )
        self.entries.append(entry)
        feedback = ActionFeedback(
            warning="\n".join(warnings),
            should_abort=bool(abort_reason),
            abort_reason=abort_reason,
        )
        return entry, feedback

    def format_compact_ledger(self, max_entries: int = 15) -> list[str]:
        """Render concise 1-line action summaries for compaction checkpoints and resume state."""
        lines: list[str] = []
        for entry in self.entries[-max_entries:]:
            target = f"({entry.target})" if entry.target else ""
            suffix = ""
            if entry.reverted_to_turn is not None:
                suffix = f" [reverted to turn {entry.reverted_to_turn}]"
            elif entry.file_hash:
                suffix = f" [hash={entry.file_hash[:8]}]"
            lines.append(f"turn {entry.turn}: {entry.tool}{target} -> {entry.status}{suffix}")
        return lines

    def _check_file_oscillation(
        self, rel_path: str, turn: int, new_hash: str
    ) -> tuple[int | None, str, str]:
        history = self._file_history.setdefault(rel_path, [])
        if history and history[-1][1] == new_hash:
            return None, "", ""

        prior_turn = next((t for t, h in history if h == new_hash), None)
        history.append((turn, new_hash))
        if prior_turn is None:
            return None, "", ""

        # Allow a single clean return to initial pre-edit state H0 (e.g., removing debug prints)
        if prior_turn == 0:
            reverts = self._initial_reverts.get(rel_path, 0) + 1
            self._initial_reverts[rel_path] = reverts
            if reverts == 1 and self._consecutive_cmd_fails < 2:
                return prior_turn, "", ""

        self._oscillation_count += 1
        if self._oscillation_count >= OSCILLATION_ABORT_COUNT:
            return (
                prior_turn,
                "",
                f"Aborted: repeated file-state oscillation (do -> undo -> redo) on '{rel_path}'.",
            )
        return (
            prior_turn,
            (
                f"[Loop warning: File '{rel_path}' reverted to its exact content from turn "
                f"{prior_turn} (do -> undo -> redo cycle). Stop toggling edits and try a "
                "different strategy.]"
            ),
            "",
        )

    def _check_command_thrash(
        self, command: str, output: str, is_error: bool
    ) -> tuple[str | None, str, str]:
        failed = is_error or _output_indicates_failure(output)
        if not failed:
            self._last_cmd_fail_sig = None
            self._consecutive_cmd_fails = 0
            return None, "", ""

        sig = _hash_command_failure(command, output)
        if sig == self._last_cmd_fail_sig:
            self._consecutive_cmd_fails += 1
        else:
            self._last_cmd_fail_sig = sig
            self._consecutive_cmd_fails = 1

        if self._consecutive_cmd_fails >= CMD_THRASH_ABORT_COUNT:
            return (
                sig,
                "",
                (
                    f"Aborted: command '{command}' failed {self._consecutive_cmd_fails} times "
                    "in a row with the same error."
                ),
            )
        if self._consecutive_cmd_fails == CMD_THRASH_WARN_COUNT:
            return (
                sig,
                (
                    f"[Loop warning: Command '{command}' has failed {self._consecutive_cmd_fails} "
                    "times with the same error. Stop repeating similar edits and rethink the fix.]"
                ),
                "",
            )
        return sig, "", ""

    def _check_stall_and_rewrites(
        self, tool_name: str, target: str, turn: int, is_error: bool
    ) -> tuple[str, str]:
        if tool_name in READ_ONLY_TOOLS:
            if turn != self._last_read_turn:
                self._consecutive_read_turns += 1
                self._last_read_turn = turn
            if self._consecutive_read_turns >= READ_STALL_ABORT_TURNS:
                return (
                    "",
                    f"Aborted: stalled in {self._consecutive_read_turns} consecutive "
                    "read-only turns without making edits or running checks.",
                )
            if self._consecutive_read_turns == READ_STALL_WARN_TURNS:
                return (
                    f"[Loop warning: {self._consecutive_read_turns} consecutive read-only turns "
                    "without making edits or running checks. Apply your fix or wrap up now.]",
                    "",
                )
            return "", ""

        self._consecutive_read_turns = 0
        self._last_read_turn = -1
        if tool_name == "write_file" and not is_error and target:
            count = self._full_rewrites.get(target, 0) + 1
            self._full_rewrites[target] = count
            if count >= REWRITE_ABORT_COUNT:
                return (
                    "",
                    f"Aborted: rewrote '{target}' from scratch {count} times without resolving the issue.",
                )
            if count == REWRITE_WARN_COUNT:
                return (
                    f"[Loop warning: Rewrote '{target}' from scratch {count} times. "
                    "Use targeted edit_file/replace_lines or rethink your approach.]",
                    "",
                )
        return "", ""


def _detect_sig_loop(tool_name: str, recent_sigs: list[tuple[str, str]]) -> str:
    """Detect consecutive identical calls (A->A) or 2-step ping-pong cycles (A->B->A->B)."""
    if len(recent_sigs) >= REPEAT_CALL_THRESHOLD:
        last = recent_sigs[-1]
        consec = 0
        for item in reversed(recent_sigs):
            if item == last:
                consec += 1
            else:
                break
        if consec >= REPEAT_CALL_THRESHOLD:
            return (
                f"[Loop warning: '{tool_name}' was called {consec} times "
                "in a row with identical arguments. Try a different approach or wrap up.]"
            )
    if (
        len(recent_sigs) >= 4
        and recent_sigs[-4:-2] == recent_sigs[-2:]
        and recent_sigs[-1] != recent_sigs[-2]
    ):
        return (
            "[Loop warning: Detected a repeating 2-step tool cycle. "
            "Change your strategy or wrap up.]"
        )
    return ""


def _normalize_path(raw: object) -> str:
    text = str(raw or "").strip()
    return text.lstrip("./") if text not in {"", "."} else text


def _extract_target(tool_name: str, args: dict[str, Any]) -> str:
    if tool_name == "execute_command":
        return str(args.get("command") or "").strip()[:120]
    for key in ("path", "directory", "pattern"):
        if args.get(key):
            return _normalize_path(args[key])[:120]
    return ""


def _hash_project_file(project_root: Path, rel_path: str) -> str | None:
    try:
        resolved = resolve_safe_path(project_root, rel_path)
    except SafetyError:
        return None
    if not resolved.is_file():
        return None
    return hashlib.sha256(resolved.read_bytes()).hexdigest()[:16]


def _output_indicates_failure(output: str) -> bool:
    first = (output.splitlines()[0] if output else "").strip().lower()
    if first.startswith(("exit_code:", "exit code:")) and not first.startswith(
        ("exit_code: 0", "exit code: 0")
    ):
        return True
    return bool(_FAILURE_MARKER_RE.search(output))


def _hash_command_failure(command: str, output: str) -> str:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    tail = "\n".join(lines[-5:])
    normalized = _TIMING_RE.sub("<time>", tail)
    payload = f"{command.strip()}\n{normalized}".encode("utf-8", errors="replace")
    return hashlib.sha256(payload).hexdigest()[:16]
