"""Two-stage threshold-based context compaction with turn-boundary and anti-thrash guardrails."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field

from agent.core.actions import ActionLedger
from agent.core.context import (
    DEFAULT_PRUNE_CHAR_THRESHOLD,
    estimate_tokens,
    prune_loop_context,
)
from agent.core.structured import generate_structured
from agent.llm.base import LLMClient, Message, TokenUsage
from agent.persistence.telemetry import TelemetryLogger
from agent.persistence.transcript import TranscriptLogger
from agent.prompts.compaction import COMPACTION_SYSTEM_PROMPT, PROMPT_VERSION

DEFAULT_COOLDOWN_TURNS = 2
DEFAULT_MAX_STAGE2_COMPACTIONS = 3
DEFAULT_MIN_SAVINGS_RATIO = 0.15
MAX_SUMMARY_INPUT_CHARS = 24_000


class CompactionCheckpoint(BaseModel):
    """Structured Stage 2 summary replacing older completed turns."""

    goal: str
    decisions: list[str] = Field(default_factory=list)
    files_modified: list[str] = Field(default_factory=list)
    key_findings: list[str] = Field(default_factory=list)
    failed_approaches: list[str] = Field(default_factory=list)
    remaining_work: list[str] = Field(default_factory=list)


class CompactionEvent(BaseModel):
    """Metrics emitted whenever Stage 1 or Stage 2 compaction shrinks context."""

    stage: int
    before_tokens: int
    after_tokens: int
    saved_tokens: int
    context_window: int
    model: str | None = None
    latency_ms: float = 0.0
    usage: TokenUsage = Field(default_factory=TokenUsage)


class CompactionController:
    """Tracks context load and triggers Stage 1 micro-pruning / Stage 2 LLM compaction."""

    def __init__(
        self,
        *,
        context_window: int,
        micro_prune_threshold: float = 0.60,
        compaction_threshold: float = 0.75,
        prune_char_threshold: int = DEFAULT_PRUNE_CHAR_THRESHOLD,
        cooldown_turns: int = DEFAULT_COOLDOWN_TURNS,
        max_stage2_compactions: int = DEFAULT_MAX_STAGE2_COMPACTIONS,
        min_savings_ratio: float = DEFAULT_MIN_SAVINGS_RATIO,
    ) -> None:
        self.context_window = max(1024, context_window)
        self.micro_prune_threshold = micro_prune_threshold
        self.compaction_threshold = compaction_threshold
        self.prune_char_threshold = prune_char_threshold
        self._cooldown_turns = cooldown_turns
        self._max_stage2 = max_stage2_compactions
        self._min_savings_ratio = min_savings_ratio
        self._last_stage2_turn = -99
        self._stage2_count = 0
        self._stage2_disabled = False
        self.peak_load_pct = 0.0
        self.total_compactions = 0
        self.total_tokens_saved = 0

    def measure_load(
        self, latest_input_tokens: int, messages: Sequence[Message]
    ) -> tuple[int, float]:
        """Return (current_tokens, load_pct) using real input_tokens or char/4 fallback."""
        tokens = latest_input_tokens if latest_input_tokens > 0 else estimate_tokens(messages)
        load_pct = round((tokens / self.context_window) * 100.0, 2)
        if load_pct > self.peak_load_pct:
            self.peak_load_pct = load_pct
        return tokens, load_pct

    def maybe_compact(
        self,
        messages: list[Message],
        *,
        turn: int,
        latest_input_tokens: int,
        client: LLMClient,
        ledger: ActionLedger | None = None,
        telemetry: TelemetryLogger | None = None,
        transcript: TranscriptLogger | None = None,
        role: str = "",
    ) -> list[CompactionEvent]:
        """Run Stage 1 micro-pruning and (if still above threshold) Stage 2 LLM compaction."""
        events: list[CompactionEvent] = []
        est_before = estimate_tokens(messages)
        reported_tokens = latest_input_tokens if latest_input_tokens > 0 else est_before
        load_ratio = reported_tokens / self.context_window

        # Stage 1: zero-LLM deterministic micro-pruning (tool_results only)
        stage1_threshold = 0 if load_ratio >= self.micro_prune_threshold else self.prune_char_threshold
        if prune_loop_context(messages, char_threshold=stage1_threshold):
            est_after = estimate_tokens(messages)
            saved = max(0, est_before - est_after)
            if saved > 0:
                after_tokens = max(est_after, reported_tokens - saved)
                ev = CompactionEvent(
                    stage=1,
                    before_tokens=reported_tokens,
                    after_tokens=after_tokens,
                    saved_tokens=saved,
                    context_window=self.context_window,
                )
                self._record_event(ev, telemetry=telemetry, transcript=transcript, role=role)
                events.append(ev)
                reported_tokens = after_tokens
                load_ratio = reported_tokens / self.context_window

        # Stage 2: structured LLM checkpoint compaction with anti-thrash guardrails
        if (
            load_ratio < self.compaction_threshold
            or self._stage2_disabled
            or self._stage2_count >= self._max_stage2
            or (turn - self._last_stage2_turn) < self._cooldown_turns
        ):
            return events

        keep_turns = 1 if self.context_window <= 12_000 else (2 if self.context_window <= 32_000 else 3)
        older, recent = _split_at_turn_boundary(messages, keep_recent_turns=keep_turns)
        if len(older) < 2:
            return events

        ev2 = self._run_stage2(
            messages=messages,
            older=older,
            recent=recent,
            turn=turn,
            before_tokens=reported_tokens,
            client=client,
            ledger=ledger,
            telemetry=telemetry,
            transcript=transcript,
            role=role,
        )
        if ev2 is not None:
            events.append(ev2)
        return events

    def _run_stage2(
        self,
        *,
        messages: list[Message],
        older: list[Message],
        recent: list[Message],
        turn: int,
        before_tokens: int,
        client: LLMClient,
        ledger: ActionLedger | None,
        telemetry: TelemetryLogger | None,
        transcript: TranscriptLogger | None,
        role: str,
    ) -> CompactionEvent | None:
        prompt = _build_compaction_prompt(older, ledger=ledger)
        try:
            checkpoint, usage, latency_ms, _ = generate_structured(
                client=client,
                prompt=prompt,
                system_instruction=COMPACTION_SYSTEM_PROMPT,
                schema=CompactionCheckpoint,
                telemetry=telemetry,
                transcript=transcript,
                role="compactor",
                prompt_version=PROMPT_VERSION,
                stage="compaction",
                max_retries=1,
            )
        except Exception:
            self._stage2_disabled = True
            return None

        checkpoint_text = _format_checkpoint_message(checkpoint, ledger=ledger)
        candidate = [messages[0], Message(role="user", content=checkpoint_text), *recent]
        est_before = estimate_tokens(messages)
        est_after = estimate_tokens(candidate)
        est_saved = max(0, est_before - est_after)
        base_tokens = max(before_tokens, est_before)
        if (est_saved / max(1, base_tokens)) < self._min_savings_ratio:
            self._stage2_disabled = True
            return None

        messages[:] = candidate
        after_tokens = max(est_after, before_tokens - est_saved)
        self._stage2_count += 1
        self._last_stage2_turn = turn
        ev = CompactionEvent(
            stage=2,
            before_tokens=before_tokens,
            after_tokens=after_tokens,
            saved_tokens=max(0, before_tokens - after_tokens),
            context_window=self.context_window,
            latency_ms=latency_ms,
            usage=usage,
        )
        self._record_event(
            ev,
            telemetry=telemetry,
            transcript=transcript,
            role=role,
            summary=checkpoint_text,
        )
        return ev

    def _record_event(
        self,
        ev: CompactionEvent,
        *,
        telemetry: TelemetryLogger | None,
        transcript: TranscriptLogger | None,
        role: str,
        summary: str = "",
    ) -> None:
        self.total_compactions += 1
        self.total_tokens_saved += ev.saved_tokens
        if transcript:
            transcript.log_compaction(
                stage=ev.stage,
                before_tokens=ev.before_tokens,
                after_tokens=ev.after_tokens,
                saved_tokens=ev.saved_tokens,
                model=ev.model,
                role=role,
                summary=summary,
            )
        if telemetry:
            log_comp = getattr(telemetry, "log_compaction", None)
            if callable(log_comp):
                log_comp(
                    stage=ev.stage,
                    before_tokens=ev.before_tokens,
                    after_tokens=ev.after_tokens,
                    saved_tokens=ev.saved_tokens,
                    context_window=ev.context_window,
                    model=ev.model,
                    latency_ms=ev.latency_ms,
                    role=role,
                )


def _split_at_turn_boundary(
    messages: list[Message], *, keep_recent_turns: int
) -> tuple[list[Message], list[Message]]:
    """Split messages[1:] into (older, recent) strictly on completed model/tool turn boundaries."""
    if len(messages) <= 1:
        return [], []
    tail = messages[1:]
    groups: list[list[Message]] = []
    idx = 0
    while idx < len(tail):
        msg = tail[idx]
        if msg.role == "model" and msg.tool_calls and idx + 1 < len(tail) and tail[idx + 1].tool_results:
            groups.append([msg, tail[idx + 1]])
            idx += 2
        else:
            groups.append([msg])
            idx += 1

    if len(groups) <= keep_recent_turns:
        return [], tail
    older_groups = groups[:-keep_recent_turns] if keep_recent_turns > 0 else groups
    recent_groups = groups[-keep_recent_turns:] if keep_recent_turns > 0 else []
    older = [m for grp in older_groups for m in grp]
    recent = [m for grp in recent_groups for m in grp]
    return older, recent


def _build_compaction_prompt(
    older: list[Message], *, ledger: ActionLedger | None = None
) -> str:
    """Serialize older completed turns (never raw thoughts) for Stage 2 summarization."""
    lines: list[str] = ["## Older Execution Turns to Compact"]
    for idx, msg in enumerate(older, start=1):
        if msg.role == "model":
            if msg.content:
                lines.append(f"[{idx} assistant] {msg.content[:1200]}")
            for tc in msg.tool_calls:
                args_preview = str(tc.args)[:300]
                lines.append(f"[{idx} tool_call] {tc.name}({args_preview})")
        else:
            if msg.content:
                lines.append(f"[{idx} user] {msg.content[:800]}")
            for tr in msg.tool_results:
                status = "ERROR" if tr.is_error else "OK"
                lines.append(f"[{idx} tool_result:{tr.name} {status}] {tr.output[:1200]}")
    body = "\n".join(lines)[:MAX_SUMMARY_INPUT_CHARS]
    if ledger and ledger.entries:
        ledger_lines = "\n".join(f"- {item}" for item in ledger.format_compact_ledger(20))
        body += f"\n\n## Recorded Action Ledger\n{ledger_lines}"
    return body


def _format_checkpoint_message(
    checkpoint: CompactionCheckpoint, *, ledger: ActionLedger | None = None
) -> str:
    """Render a clean user checkpoint message pinned with deterministic ActionLedger lines."""
    sections = [
        "[Context compacted — earlier tool turns summarized below; original verbatim history is saved on disk]",
        f"Goal: {checkpoint.goal}",
    ]
    if checkpoint.decisions:
        sections.append("Decisions:\n" + "\n".join(f"- {d}" for d in checkpoint.decisions))
    if checkpoint.files_modified:
        sections.append("Files modified: " + ", ".join(checkpoint.files_modified))
    if checkpoint.key_findings:
        sections.append("Key findings:\n" + "\n".join(f"- {f}" for f in checkpoint.key_findings))
    if checkpoint.failed_approaches:
        sections.append(
            "Failed approaches (do NOT repeat):\n"
            + "\n".join(f"- {f}" for f in checkpoint.failed_approaches)
        )
    if checkpoint.remaining_work:
        sections.append(
            "Remaining work:\n" + "\n".join(f"- {w}" for w in checkpoint.remaining_work)
        )
    if ledger and ledger.entries:
        sections.append(
            "Action ledger (deterministic):\n"
            + "\n".join(f"- {item}" for item in ledger.format_compact_ledger(12))
        )
    return "\n\n".join(sections)
