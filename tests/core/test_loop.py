"""Tests for agent.core.loop bounded tool execution."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from agent.config import AgentConfig
from agent.core.loop import run_tool_loop
from agent.llm.base import LLMResponse, Message, StreamCallback, TokenUsage, ToolCall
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
