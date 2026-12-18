"""Bounded tool-calling execution loop owned by Python."""

from __future__ import annotations

import time
from typing import Any, Protocol

from pydantic import BaseModel, Field

from agent.llm.base import LLMClient, Message, TokenUsage, ToolCall, ToolResult
from agent.persistence.telemetry import TelemetryLogger
from agent.tools.registry import ToolRegistry


class LoopObserver(Protocol):
    """UI/progress callbacks invoked during tool-loop execution."""

    def on_step_start(self, step: int, max_steps: int) -> None: ...
    def on_thought(self, chunk: str) -> None: ...
    def on_text(self, chunk: str) -> None: ...
    def on_step_end(self) -> None: ...
    def on_tool_start(self, name: str, args: dict[str, Any]) -> None: ...
    def on_tool_end(self, name: str, output: str, is_error: bool) -> None: ...


class LoopResult(BaseModel):
    """Summary returned when a bounded tool-calling loop finishes."""

    final_text: str
    model: str
    turns: int
    tool_calls_made: int = 0
    usage: TokenUsage = Field(default_factory=TokenUsage)
    total_latency_ms: float = 0.0
    exhausted: bool = False


def run_tool_loop(
    *,
    messages: list[Message],
    client: LLMClient,
    tools: ToolRegistry,
    system_instruction: str,
    max_turns: int,
    telemetry: TelemetryLogger | None = None,
    prompt_version: str | None = None,
    observer: LoopObserver | None = None,
) -> LoopResult:
    """Execute model + tool turns until a final answer or max_turns is reached."""
    usage = TokenUsage()
    total_latency_ms = 0.0
    tool_calls_made = 0
    last_model = ""

    for turn in range(1, max_turns + 1):
        if observer:
            observer.on_step_start(turn, max_turns)
        try:
            response = client.generate(
                messages,
                system_instruction=system_instruction,
                tools=tools.specs,
                on_thought=observer.on_thought if observer else None,
                on_text=observer.on_text if observer else None,
            )
        finally:
            if observer:
                observer.on_step_end()

        last_model = response.model
        usage = _add_usage(usage, response.usage)
        total_latency_ms += response.latency_ms
        if telemetry:
            telemetry.log_llm_call(
                response,
                prompt_version=prompt_version,
                metadata={"loop_turn": turn, "tool_calls": len(response.tool_calls)},
            )

        messages.append(
            Message(role="model", content=response.text, tool_calls=response.tool_calls)
        )
        if not response.tool_calls:
            return LoopResult(
                final_text=response.text,
                model=last_model,
                turns=turn,
                tool_calls_made=tool_calls_made,
                usage=usage,
                total_latency_ms=round(total_latency_ms, 2),
                exhausted=False,
            )

        results = _execute_tool_calls(
            response.tool_calls, tools=tools, telemetry=telemetry, observer=observer
        )
        tool_calls_made += len(results)
        messages.append(Message(role="user", tool_results=results))

    return LoopResult(
        final_text=(
            f"Stopped after reaching the maximum limit of {max_turns} tool-calling turns."
        ),
        model=last_model,
        turns=max_turns,
        tool_calls_made=tool_calls_made,
        usage=usage,
        total_latency_ms=round(total_latency_ms, 2),
        exhausted=True,
    )


def _execute_tool_calls(
    tool_calls: list[ToolCall],
    *,
    tools: ToolRegistry,
    telemetry: TelemetryLogger | None,
    observer: LoopObserver | None,
) -> list[ToolResult]:
    """Run each requested tool call sequentially and record telemetry."""
    results: list[ToolResult] = []
    for tc in tool_calls:
        if observer:
            observer.on_tool_start(tc.name, tc.args)
        start = time.perf_counter()
        output, is_error = tools.execute(tc.name, tc.args)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        if telemetry:
            telemetry.log_tool_call(tc.name, is_error=is_error, latency_ms=latency_ms)
        if observer:
            observer.on_tool_end(tc.name, output, is_error)
        results.append(
            ToolResult(
                name=tc.name,
                output=output,
                is_error=is_error,
                call_id=tc.call_id,
            )
        )
    return results


def _add_usage(a: TokenUsage, b: TokenUsage) -> TokenUsage:
    return TokenUsage(
        input_tokens=a.input_tokens + b.input_tokens,
        output_tokens=a.output_tokens + b.output_tokens,
        total_tokens=a.total_tokens + b.total_tokens,
    )
