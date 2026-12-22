"""Tests for two-stage threshold-based context compaction and guardrails."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from agent.core.actions import ActionLedger
from agent.core.compaction import CompactionCheckpoint, CompactionController
from agent.llm.base import LLMResponse, Message, StreamCallback, TokenUsage, ToolCall, ToolResult
from agent.persistence.transcript import TranscriptLogger
from agent.tools.registry import ToolSpec


class _CheckpointClient:
    def __init__(self, checkpoint: CompactionCheckpoint) -> None:
        self._checkpoint = checkpoint
        self.calls = 0

    def generate(
        self,
        messages: Sequence[Message],
        *,
        system_instruction: str | None = None,
        response_schema: type[BaseModel] | None = None,
        tools: Sequence[ToolSpec] | None = None,
        on_thought: StreamCallback | None = None,
        on_text: StreamCallback | None = None,
    ) -> LLMResponse:
        self.calls += 1
        return LLMResponse(
            model="compactor-lite",
            text=self._checkpoint.model_dump_json(),
            parsed=self._checkpoint,
            usage=TokenUsage(input_tokens=200, output_tokens=60, total_tokens=260),
            latency_ms=40.0,
        )


def _pair(call_id: str, name: str, args: dict, output: str, sig: bytes | None = None) -> list[Message]:
    return [
        Message(
            role="model",
            tool_calls=[ToolCall(name=name, args=args, call_id=call_id, thought_signature=sig)],
        ),
        Message(role="user", tool_results=[ToolResult(name=name, output=output, call_id=call_id)]),
    ]


def test_stage2_compaction_preserves_turn_boundaries_and_pins_action_ledger(tmp_path: Path) -> None:
    msgs = [
        Message(role="user", content="Implement feature X"),
        *_pair("c1", "read_file", {"path": "a.py"}, "line\n" * 600, sig=b"sig1"),
        *_pair("c2", "read_file", {"path": "b.py"}, "line\n" * 600, sig=b"sig2"),
        *_pair("c3", "read_file", {"path": "c.py"}, "line\n" * 600, sig=b"sig3"),
        *_pair("c4", "read_file", {"path": "d.py"}, "latest read", sig=b"sig4"),
    ]
    ledger = ActionLedger(project_root=tmp_path)
    ledger.record(turn=1, tool_name="read_file", args={"path": "a.py"}, output="ok", is_error=False)
    transcript = TranscriptLogger(tmp_path, session_id="comp-test")
    checkpoint = CompactionCheckpoint(
        goal="Implement feature X",
        files_modified=["a.py"],
        failed_approaches=["Direct regex failed on nested tokens"],
        remaining_work=["Finish parser in d.py"],
    )
    client = _CheckpointClient(checkpoint)
    controller = CompactionController(
        context_window=4_000,
        micro_prune_threshold=0.60,
        compaction_threshold=0.75,
    )

    events = controller.maybe_compact(
        msgs,
        turn=4,
        latest_input_tokens=3_400,
        client=client,
        ledger=ledger,
        transcript=transcript,
        role="worker",
    )

    assert client.calls == 1
    assert any(ev.stage == 2 for ev in events)
    assert controller.total_compactions >= 1
    assert controller.total_tokens_saved > 0
    # Original user task prompt stays first; checkpoint is a clean user message; recent pair stays intact
    assert msgs[0].content == "Implement feature X"
    assert msgs[1].role == "user"
    assert "Context compacted" in msgs[1].content
    assert "Direct regex failed on nested tokens" in msgs[1].content
    assert "turn 1: read_file(a.py)" in msgs[1].content
    # Most recent model/tool_result turn kept together with thought_signature intact
    assert msgs[-2].role == "model"
    assert msgs[-2].tool_calls[0].thought_signature == b"sig4"
    assert msgs[-1].tool_results[0].call_id == "c4"
    # Compaction event persisted in verbatim session log
    entries = transcript.load_entries()
    assert any(e.event_type == "compaction" and e.metadata["compaction_stage"] == 2 for e in entries)


def test_stage2_respects_cooldown_and_minimum_savings_anti_thrash() -> None:
    msgs = [
        Message(role="user", content="Task"),
        *_pair("c1", "read_file", {"path": "a.py"}, "x" * 2000),
        *_pair("c2", "read_file", {"path": "b.py"}, "y" * 2000),
        *_pair("c3", "read_file", {"path": "c.py"}, "z" * 100),
    ]
    checkpoint = CompactionCheckpoint(goal="Task", remaining_work=["Continue"])
    client = _CheckpointClient(checkpoint)
    controller = CompactionController(
        context_window=2_000,
        compaction_threshold=0.75,
        cooldown_turns=3,
    )

    ev1 = controller.maybe_compact(msgs, turn=3, latest_input_tokens=1_700, client=client)
    assert any(e.stage == 2 for e in ev1)
    assert client.calls == 1

    # Immediate next turn within cooldown should NOT trigger Stage 2 again
    msgs.extend(_pair("c4", "read_file", {"path": "d.py"}, "w" * 2000))
    ev2 = controller.maybe_compact(msgs, turn=4, latest_input_tokens=1_800, client=client)
    assert not any(e.stage == 2 for e in ev2)
    assert client.calls == 1


def test_stage2_aborts_if_savings_below_floor() -> None:
    msgs = [
        Message(role="user", content="Tiny task"),
        *_pair("c1", "read_file", {"path": "a.py"}, "ok"),
        *_pair("c2", "read_file", {"path": "b.py"}, "ok"),
        *_pair("c3", "read_file", {"path": "c.py"}, "ok"),
    ]
    huge_checkpoint = CompactionCheckpoint(
        goal="Tiny task",
        key_findings=["Very verbose finding " * 80],
    )
    client = _CheckpointClient(huge_checkpoint)
    controller = CompactionController(
        context_window=2_000,
        compaction_threshold=0.75,
        min_savings_ratio=0.15,
    )
    original_len = len(msgs)

    events = controller.maybe_compact(msgs, turn=3, latest_input_tokens=1_600, client=client)
    assert not any(e.stage == 2 for e in events)
    assert len(msgs) == original_len
    # Anti-thrash disabled further Stage 2 calls for this loop
    controller.maybe_compact(msgs, turn=10, latest_input_tokens=1_600, client=client)
    assert client.calls == 1


def test_stage1_does_not_compact_when_headroom_is_large() -> None:
    msgs = [
        Message(role="user", content="Work"),
        *_pair("c1", "read_file", {"path": "a.py"}, "x" * 12_000),
        *_pair("c2", "read_file", {"path": "a.py"}, "x" * 12_000),
    ]
    client = _CheckpointClient(CompactionCheckpoint(goal="Work"))
    controller = CompactionController(context_window=100_000, micro_prune_threshold=0.60)

    # 6,000 tokens is only 6% of 100k — must NOT trigger Stage 1 or touch messages
    events = controller.maybe_compact(msgs, turn=2, latest_input_tokens=6_000, client=client)
    assert events == []
    assert msgs[2].tool_results[0].output == "x" * 12_000
