"""Tests for agent.core.loop bounded tool execution."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from agent.config import AgentConfig
from agent.core.loop import run_tool_loop
from agent.core.schemas import IntentDecision
from agent.core.structured import generate_structured
from agent.llm.base import (
    LLMResponse,
    Message,
    RepetitionLoopError,
    StreamCallback,
    TokenUsage,
    ToolCall,
)
from agent.persistence.telemetry import TelemetryLogger
from agent.tools.registry import ToolSpec, build_toolset


class _ScriptedLLMClient:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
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
        resp = self._responses.pop(0)
        if resp.thoughts and on_thought:
            on_thought(resp.thoughts)
        if resp.text and on_text:
            on_text(resp.text)
        return resp


class _RecordingObserver:
    def __init__(self) -> None:
        self.events: list[str] = []

    def on_step_start(self, step: int, max_steps: int) -> None:
        self.events.append(f"step_start:{step}")

    def on_thought(self, chunk: str) -> None:
        self.events.append(f"thought:{chunk}")

    def on_text(self, chunk: str) -> None:
        self.events.append(f"text:{chunk}")

    def on_step_end(self) -> None:
        self.events.append("step_end")

    def on_tool_start(self, name: str, args: dict[str, Any]) -> None:
        self.events.append(f"tool_start:{name}")

    def on_tool_end(self, name: str, output: str, is_error: bool) -> None:
        self.events.append(f"tool_end:{name}:err={is_error}")


def test_run_tool_loop_writes_file_and_emits_progress(tmp_path: Path) -> None:
    config = AgentConfig(project_root=tmp_path)
    tools = build_toolset("worker", tmp_path, config)
    telemetry = TelemetryLogger(tmp_path)
    observer = _RecordingObserver()
    client = _ScriptedLLMClient(
        [
            LLMResponse(
                model="neon-test",
                thoughts="Creating app.py",
                tool_calls=[
                    ToolCall(
                        name="write_file",
                        args={"path": "app.py", "content": "print('hello')\n"},
                    )
                ],
                usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
                latency_ms=20.0,
            ),
            LLMResponse(
                model="neon-test",
                text="Created app.py.",
                usage=TokenUsage(input_tokens=12, output_tokens=4, total_tokens=16),
                latency_ms=15.0,
            ),
        ]
    )

    messages = [Message(role="user", content="Create app.py")]
    result = run_tool_loop(
        messages=messages,
        client=client,
        tools=tools,
        system_instruction="Use tools.",
        max_turns=5,
        telemetry=telemetry,
        observer=observer,
    )

    assert not result.exhausted
    assert result.final_text == "Created app.py."
    assert result.turns == 2
    assert result.tool_calls_made == 1
    assert result.usage.total_tokens == 31
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "print('hello')\n"
    assert "thought:Creating app.py" in observer.events
    assert "tool_start:write_file" in observer.events
    assert "tool_end:write_file:err=False" in observer.events


def test_run_tool_loop_enforces_max_turns(tmp_path: Path) -> None:
    config = AgentConfig(project_root=tmp_path)
    tools = build_toolset("worker", tmp_path, config)
    infinite_call = LLMResponse(
        model="neon-test",
        tool_calls=[ToolCall(name="list_files", args={"directory": "."})],
    )
    client = _ScriptedLLMClient([infinite_call, infinite_call, infinite_call])

    result = run_tool_loop(
        messages=[Message(role="user", content="Loop forever")],
        client=client,
        tools=tools,
        system_instruction="Use tools.",
        max_turns=2,
    )

    assert result.exhausted is True
    assert result.turns == 2
    assert result.tool_calls_made == 2


def test_run_tool_loop_injects_budget_and_repeat_warnings(tmp_path: Path) -> None:
    config = AgentConfig(project_root=tmp_path)
    tools = build_toolset("worker", tmp_path, config)
    seen_messages: list[list[Message]] = []

    class _CapturingClient(_ScriptedLLMClient):
        def generate(self, messages, **kwargs):
            seen_messages.append(list(messages))
            return super().generate(messages, **kwargs)

    same_call = LLMResponse(
        model="neon-test",
        tool_calls=[ToolCall(name="list_files", args={"directory": "."})],
    )
    client = _CapturingClient(
        [same_call, same_call, LLMResponse(model="neon-test", text="Wrapped up cleanly.")]
    )

    result = run_tool_loop(
        messages=[Message(role="user", content="Check files")],
        client=client,
        tools=tools,
        system_instruction="Use tools.",
        max_turns=3,
    )

    assert result.exhausted is False
    assert result.final_text == "Wrapped up cleanly."
    # After turn 1 (2 turns left) -> budget notice injected
    assert "Budget notice: 2 turn(s) remaining" in seen_messages[1][-1].content
    # After turn 2 (exact same call twice + 1 turn left) -> both warnings injected
    assert "Loop warning" in seen_messages[2][-1].tool_results[0].output
    assert "Budget notice: 1 turn(s) remaining" in seen_messages[2][-1].content


def test_run_tool_loop_detects_ping_pong_and_malformed_args(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    config = AgentConfig(project_root=tmp_path)
    tools = build_toolset("worker", tmp_path, config)
    seen_messages: list[list[Message]] = []

    class _CapturingClient(_ScriptedLLMClient):
        def generate(self, messages, **kwargs):
            seen_messages.append(list(messages))
            return super().generate(messages, **kwargs)

    call_a = LLMResponse(model="m", tool_calls=[ToolCall(name="list_files", args={})])
    call_b = LLMResponse(
        model="m",
        tool_calls=[
            ToolCall(
                name="edit_file",
                args={},
                raw_args_error="Malformed JSON arguments for 'edit_file': Expecting value",
            )
        ],
    )
    client = _CapturingClient(
        [call_a, call_b, call_a, call_b, LLMResponse(model="m", text="Done.")]
    )

    result = run_tool_loop(
        messages=[Message(role="user", content="Edit")],
        client=client,
        tools=tools,
        system_instruction="Use tools.",
        max_turns=6,
    )

    assert not result.exhausted
    assert "Malformed JSON arguments" in seen_messages[2][-1].tool_results[0].output
    assert "repeating 2-step tool cycle" in seen_messages[4][-1].tool_results[0].output


def test_run_tool_loop_recovers_from_repetition_loop_error(tmp_path: Path) -> None:
    config = AgentConfig(project_root=tmp_path)
    tools = build_toolset("worker", tmp_path, config)

    class _FlakyClient:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, messages, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RepetitionLoopError("looping")
            return LLMResponse(model="m", text="Recovered cleanly.")

    result = run_tool_loop(
        messages=[Message(role="user", content="Do task")],
        client=_FlakyClient(),
        tools=tools,
        system_instruction="Use tools.",
        max_turns=3,
    )
    assert not result.exhausted
    assert result.final_text == "Recovered cleanly."


def test_generate_structured_repairs_invalid_json_once() -> None:
    client = _ScriptedLLMClient(
        [
            LLMResponse(model="m", text="{not valid json"),
            LLMResponse(model="m", text='{"action": "proceed", "request_kind": "new_task", "reply": ""}'),
        ]
    )
    decision, _, _, calls = generate_structured(
        client=client,
        prompt="Create app",
        system_instruction="Triage.",
        schema=IntentDecision,
        stage="intent",
    )
    assert decision.action == "proceed"
    assert calls == 2


def test_generate_structured_retries_after_timeout() -> None:
    class _TimeoutOnceClient:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, messages, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise TimeoutError("timed out")
            return LLMResponse(
                model="m",
                text='{"action": "proceed", "request_kind": "new_task", "reply": ""}',
            )

    decision, _, _, calls = generate_structured(
        client=_TimeoutOnceClient(),
        prompt="Review diff",
        system_instruction="Review.",
        schema=IntentDecision,
        stage="task_review:T1",
    )
    assert decision.action == "proceed"
    assert calls == 2


def test_budget_notice_omits_edit_instruction_for_read_only_tools(tmp_path: Path) -> None:
    config = AgentConfig(project_root=tmp_path)
    read_tools = build_toolset("orchestrator", tmp_path, config)
    seen_messages: list[list[Message]] = []

    class _CapturingClient(_ScriptedLLMClient):
        def generate(self, messages, **kwargs):
            seen_messages.append(list(messages))
            return super().generate(messages, **kwargs)

    client = _CapturingClient(
        [
            LLMResponse(model="m", tool_calls=[ToolCall(name="list_files", args={})]),
            LLMResponse(model="m", text="Summary."),
        ]
    )
    run_tool_loop(
        messages=[Message(role="user", content="Inspect")],
        client=client,
        tools=read_tools,
        system_instruction="Read only.",
        max_turns=2,
    )
    notice = seen_messages[1][-1].content
    assert "Budget notice" in notice
    assert "edits" not in notice
    assert "read-only summary" in notice


def test_run_tool_loop_aborts_on_repeated_file_oscillation(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    config = AgentConfig(project_root=tmp_path)
    tools = build_toolset("worker", tmp_path, config)
    client = _ScriptedLLMClient(
        [
            LLMResponse(
                model="m",
                tool_calls=[ToolCall(name="write_file", args={"path": "app.py", "content": "x = 2\n"})],
            ),
            LLMResponse(
                model="m",
                tool_calls=[ToolCall(name="write_file", args={"path": "app.py", "content": "x = 1\n"})],
            ),
            LLMResponse(
                model="m",
                tool_calls=[ToolCall(name="write_file", args={"path": "app.py", "content": "x = 2\n"})],
            ),
            LLMResponse(
                model="m",
                tool_calls=[ToolCall(name="write_file", args={"path": "app.py", "content": "x = 1\n"})],
            ),
            LLMResponse(model="m", text="Should not reach here."),
        ]
    )

    result = run_tool_loop(
        messages=[Message(role="user", content="Fix app.py")],
        client=client,
        tools=tools,
        system_instruction="Use tools.",
        max_turns=8,
        project_root=tmp_path,
    )

    assert result.exhausted is True
    assert "oscillation" in result.final_text
    assert result.turns == 4
    assert len(result.action_summary) == 4


def test_run_tool_loop_tracks_context_load_and_runs_stage2_compaction(tmp_path: Path) -> None:
    from io import StringIO
    from rich.console import Console
    from agent.core.compaction import CompactionCheckpoint
    from agent.ui import TerminalUI

    for name in ("a.py", "b.py", "c.py", "d.py"):
        (tmp_path / name).write_text("x = 1\n" * 400, encoding="utf-8")

    config = AgentConfig(project_root=tmp_path)
    tools = build_toolset("worker", tmp_path, config)
    telemetry = TelemetryLogger(tmp_path)
    buf = StringIO()
    ui = TerminalUI(console=Console(file=buf, force_terminal=False, width=120))

    worker_client = _ScriptedLLMClient(
        [
            LLMResponse(
                model="local-qwen",
                tool_calls=[ToolCall(name="read_file", args={"path": "a.py"}, call_id="c1")],
                usage=TokenUsage(input_tokens=600, output_tokens=50, total_tokens=650),
            ),
            LLMResponse(
                model="local-qwen",
                tool_calls=[ToolCall(name="read_file", args={"path": "b.py"}, call_id="c2")],
                usage=TokenUsage(input_tokens=1_200, output_tokens=50, total_tokens=1_250),
            ),
            LLMResponse(
                model="local-qwen",
                tool_calls=[ToolCall(name="read_file", args={"path": "c.py"}, call_id="c3")],
                usage=TokenUsage(input_tokens=1_700, output_tokens=50, total_tokens=1_750),
            ),
            LLMResponse(
                model="local-qwen",
                text="All done.",
                usage=TokenUsage(input_tokens=500, output_tokens=30, total_tokens=530),
            ),
        ]
    )
    cp = CompactionCheckpoint(goal="Inspect files", remaining_work=["Summarize"])
    comp_client = _ScriptedLLMClient(
        [
            LLMResponse(
                model="fast-compactor",
                text=cp.model_dump_json(),
                parsed=cp,
                usage=TokenUsage(input_tokens=300, output_tokens=40, total_tokens=340),
            )
        ]
    )

    result = run_tool_loop(
        messages=[Message(role="user", content="Read files")],
        client=worker_client,
        compaction_client=comp_client,
        tools=tools,
        system_instruction="Use tools.",
        max_turns=6,
        telemetry=telemetry,
        project_root=tmp_path,
        context_window=2_000,
        compaction_threshold=0.75,
        observer=ui,
    )

    assert not result.exhausted
    assert result.peak_context_load_pct == 85.0
    assert result.compaction_count >= 1
    assert result.tokens_saved_by_compaction > 0
    assert comp_client.calls == 1
    rendered = buf.getvalue()
    assert "ctx 85%" in rendered
    assert "Compacted context (stage 2)" in rendered
