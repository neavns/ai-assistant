"""Bounded tool-calling execution loop owned by Python."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Protocol

from pydantic import BaseModel, Field

from agent.core.actions import ActionLedger
from agent.core.compaction import CompactionController
from agent.core.context import DEFAULT_PRUNE_CHAR_THRESHOLD
from agent.llm.base import (
    LLMClient,
    Message,
    RepetitionLoopError,
    TokenUsage,
    ToolCall,
    ToolResult,
)
from agent.persistence.telemetry import TelemetryLogger, add_costs, estimate_cost_usd
from agent.persistence.transcript import TranscriptLogger
from agent.tools.registry import ToolRegistry

BUDGET_WARNING_THRESHOLD = 2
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
    action_summary: list[str] = Field(default_factory=list)
    peak_context_load_pct: float = 0.0
    compaction_count: int = 0
    tokens_saved_by_compaction: int = 0


def run_tool_loop(
    *,
    messages: list[Message],
    client: LLMClient,
    tools: ToolRegistry,
    system_instruction: str,
    max_turns: int,
    telemetry: TelemetryLogger | None = None,
    transcript: TranscriptLogger | None = None,
    project_root: Path | None = None,
    compaction_client: LLMClient | None = None,
    context_window: int | None = None,
    micro_prune_threshold: float = 0.60,
    compaction_threshold: float = 0.75,
    role: str = "",
    stage: str = "",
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
    ledger = ActionLedger(project_root=project_root)
    compactor = CompactionController(
        context_window=context_window or 100_000,
        micro_prune_threshold=micro_prune_threshold,
        compaction_threshold=compaction_threshold,
        prune_char_threshold=prune_char_threshold,
    )
    repetition_recoveries = 0

    def _finish(final_text: str, *, turns: int, exhausted: bool) -> LoopResult:
        return LoopResult(
            final_text=final_text,
            model=last_model,
            turns=turns,
            tool_calls_made=tool_calls_made,
            usage=usage,
            estimated_cost_usd=total_cost,
            total_latency_ms=round(total_latency_ms, 2),
            exhausted=exhausted,
            action_summary=ledger.format_compact_ledger(),
            peak_context_load_pct=compactor.peak_load_pct,
            compaction_count=compactor.total_compactions,
            tokens_saved_by_compaction=compactor.total_tokens_saved,
        )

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
            return _finish("Aborted: model entered a repetition loop.", turns=turn, exhausted=True)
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
        ctx_tokens, load_pct = compactor.measure_load(response.usage.input_tokens, messages)
        on_turn_metrics = getattr(observer, "on_turn_metrics", None)
        if callable(on_turn_metrics):
            on_turn_metrics(
                response.model,
                response.usage,
                response.latency_ms,
                context_tokens=ctx_tokens,
                context_window=compactor.context_window,
            )
        if telemetry:
            telemetry.log_llm_call(
                response,
                prompt_version=prompt_version,
                metadata={
                    "loop_turn": turn,
                    "tool_calls": len(response.tool_calls),
                    "context_tokens": ctx_tokens,
                    "context_window": compactor.context_window,
                    "context_load_pct": load_pct,
                },
            )
        if transcript:
            transcript.log_llm_turn(
                response,
                role=role,
                stage=stage,
                turn=turn,
                prompt_version=prompt_version,
            )

        messages.append(
            Message(role="model", content=response.text, tool_calls=response.tool_calls)
        )
        if not response.tool_calls:
            return _finish(response.text, turns=turn, exhausted=False)

        results, abort_reason = _execute_tool_calls(
            response.tool_calls,
            tools=tools,
            telemetry=telemetry,
            transcript=transcript,
            ledger=ledger,
            role=role,
            stage=stage,
            turn=turn,
            observer=observer,
        )
        tool_calls_made += len(results)
        if abort_reason:
            return _finish(abort_reason, turns=turn, exhausted=True)
        has_write_tools = bool(set(tools.names) & {"write_file", "edit_file", "replace_lines"})
        notice = _budget_notice(turn, max_turns, has_write_tools=has_write_tools)
        messages.append(Message(role="user", content=notice, tool_results=results))
        comp_events = compactor.maybe_compact(
            messages,
            turn=turn,
            latest_input_tokens=response.usage.input_tokens,
            client=compaction_client or client,
            ledger=ledger,
            telemetry=telemetry,
            transcript=transcript,
            role=role,
        )
        for ev in comp_events:
            usage = _add_usage(usage, ev.usage)
            total_latency_ms += ev.latency_ms
            on_compaction = getattr(observer, "on_compaction", None)
            if callable(on_compaction):
                on_compaction(ev.stage, ev.before_tokens, ev.after_tokens, ev.context_window)

    return _finish(
        f"Stopped after reaching the maximum limit of {max_turns} tool-calling turns.",
        turns=max_turns,
        exhausted=True,
    )


def _execute_tool_calls(
    tool_calls: list[ToolCall],
    *,
    tools: ToolRegistry,
    telemetry: TelemetryLogger | None,
    transcript: TranscriptLogger | None = None,
    ledger: ActionLedger,
    role: str = "",
    stage: str = "",
    turn: int = 0,
    observer: LoopObserver | None,
) -> tuple[list[ToolResult], str]:
    """Run requested tool calls sequentially, recording actions and detecting loops."""
    results: list[ToolResult] = []
    abort_reason = ""
    for tc in tool_calls:
        if observer:
            observer.on_tool_start(tc.name, tc.args)
        ledger.capture_initial_state(tc.name, tc.args)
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
        if transcript:
            transcript.log_tool_result(
                tc.name,
                output,
                is_error=is_error,
                role=role,
                stage=stage,
                turn=turn,
                call_id=tc.call_id,
            )

        entry, feedback = ledger.record(
            turn=turn, tool_name=tc.name, args=tc.args, output=output, is_error=is_error
        )
        if transcript:
            transcript.log_action(entry.model_dump(), role=role, stage=stage, turn=turn)
        if feedback.warning:
            output = f"{output}\n{feedback.warning}"
        if feedback.should_abort and not abort_reason:
            abort_reason = feedback.abort_reason

        results.append(
            ToolResult(
                name=tc.name,
                output=output,
                is_error=is_error,
                call_id=tc.call_id,
            )
        )
    return results, abort_reason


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
