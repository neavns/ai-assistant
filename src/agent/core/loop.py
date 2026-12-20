"""Bounded tool-calling execution loop owned by Python."""

from __future__ import annotations

import json
import time
from typing import Any, Protocol

from pydantic import BaseModel, Field

from agent.core.context import DEFAULT_PRUNE_CHAR_THRESHOLD, prune_loop_context
from agent.llm.base import (
    LLMClient,
    Message,
    RepetitionLoopError,
    TokenUsage,
    ToolCall,
    ToolResult,
)
from agent.persistence.telemetry import TelemetryLogger, add_costs, estimate_cost_usd
from agent.tools.registry import ToolRegistry

BUDGET_WARNING_THRESHOLD = 2
REPEAT_CALL_THRESHOLD = 2
RECENT_SIG_WINDOW = 8
MAX_REPETITION_RECOVERIES = 1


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
    estimated_cost_usd: float | None = None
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
    prune_char_threshold: int = DEFAULT_PRUNE_CHAR_THRESHOLD,
) -> LoopResult:
    """Execute model + tool turns until a final answer or max_turns is reached."""
    usage = TokenUsage()
    total_cost: float | None = None
    total_latency_ms = 0.0
    tool_calls_made = 0
    last_model = ""
    recent_sigs: list[tuple[str, str]] = []
    repetition_recoveries = 0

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
        except RepetitionLoopError:
            if repetition_recoveries < MAX_REPETITION_RECOVERIES and turn < max_turns:
                repetition_recoveries += 1
                messages.append(
                    Message(
                        role="user",
                        content=(
                            "[System notice: Your previous turn entered a repetition loop and "
                            "was aborted. Skip long deliberation and make one concrete tool call "
                            "or provide your final summary now.]"
                        ),
                    )
                )
                continue
            return LoopResult(
                final_text="Aborted: model entered a repetition loop.",
                model=last_model,
                turns=turn,
                tool_calls_made=tool_calls_made,
                usage=usage,
                estimated_cost_usd=total_cost,
                total_latency_ms=round(total_latency_ms, 2),
                exhausted=True,
            )
        finally:
            if observer:
                observer.on_step_end()

        last_model = response.model
        usage = _add_usage(usage, response.usage)
        call_cost = estimate_cost_usd(
            response.model,
            response.usage.input_tokens,
            response.usage.output_tokens,
            provider=response.provider or None,
        )
        total_cost = add_costs(total_cost, call_cost)
        total_latency_ms += response.latency_ms
        on_turn_metrics = getattr(observer, "on_turn_metrics", None)
        if callable(on_turn_metrics):
            on_turn_metrics(response.model, response.usage, response.latency_ms)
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
                estimated_cost_usd=total_cost,
                total_latency_ms=round(total_latency_ms, 2),
                exhausted=False,
            )

        results = _execute_tool_calls(
            response.tool_calls,
            tools=tools,
            telemetry=telemetry,
            observer=observer,
            recent_sigs=recent_sigs,
        )
        tool_calls_made += len(results)
        has_write_tools = bool(set(tools.names) & {"write_file", "edit_file", "replace_lines"})
        notice = _budget_notice(turn, max_turns, has_write_tools=has_write_tools)
        messages.append(Message(role="user", content=notice, tool_results=results))
        prune_loop_context(messages, char_threshold=prune_char_threshold)

    return LoopResult(
        final_text=(
            f"Stopped after reaching the maximum limit of {max_turns} tool-calling turns."
        ),
        model=last_model,
        turns=max_turns,
        tool_calls_made=tool_calls_made,
        usage=usage,
        estimated_cost_usd=total_cost,
        total_latency_ms=round(total_latency_ms, 2),
        exhausted=True,
    )


def _execute_tool_calls(
    tool_calls: list[ToolCall],
    *,
    tools: ToolRegistry,
    telemetry: TelemetryLogger | None,
    observer: LoopObserver | None,
    recent_sigs: list[tuple[str, str]],
) -> list[ToolResult]:
    """Run each requested tool call sequentially, flagging repeated or ping-pong loops."""
    results: list[ToolResult] = []
    for tc in tool_calls:
        if observer:
            observer.on_tool_start(tc.name, tc.args)
        start = time.perf_counter()
        if tc.raw_args_error:
            output, is_error = f"Error: {tc.raw_args_error}", True
        else:
            output, is_error = tools.execute(tc.name, tc.args)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        if telemetry:
            meta = {"syntax_warning": True} if "— WARNING:" in output else None
            telemetry.log_tool_call(tc.name, is_error=is_error, latency_ms=latency_ms, metadata=meta)
        if observer:
            observer.on_tool_end(tc.name, output, is_error)

        sig = (tc.name, json.dumps(tc.args, sort_keys=True, default=str))
        recent_sigs.append(sig)
        if len(recent_sigs) > RECENT_SIG_WINDOW:
            del recent_sigs[:-RECENT_SIG_WINDOW]
        warning = _detect_loop_warning(tc.name, recent_sigs)
        if warning:
            output = f"{output}\n{warning}"

        results.append(
            ToolResult(
                name=tc.name,
                output=output,
                is_error=is_error,
                call_id=tc.call_id,
            )
        )
    return results


def _detect_loop_warning(tool_name: str, recent_sigs: list[tuple[str, str]]) -> str:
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


def _budget_notice(turn: int, max_turns: int, *, has_write_tools: bool = True) -> str:
    """Return a wrap-up reminder tailored to whether the active toolset can edit files."""
    remaining = max_turns - turn
    if 0 < remaining <= BUDGET_WARNING_THRESHOLD:
        if has_write_tools:
            return (
                f"[Budget notice: {remaining} turn(s) remaining. Stop exploratory calls, "
                "complete only essential edits, and provide your final summary.]"
            )
        return (
            f"[Budget notice: {remaining} turn(s) remaining. Stop exploratory calls "
            "and provide your concise read-only summary now.]"
        )
    return ""


def _add_usage(a: TokenUsage, b: TokenUsage) -> TokenUsage:
    return TokenUsage(
        input_tokens=a.input_tokens + b.input_tokens,
        output_tokens=a.output_tokens + b.output_tokens,
        total_tokens=a.total_tokens + b.total_tokens,
    )
