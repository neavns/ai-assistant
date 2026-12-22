"""Read-only codebase inspection and structured Plan generation helpers."""

from __future__ import annotations

from pathlib import Path

from agent.agents.reviewer import format_review_feedback
from agent.config import AgentConfig
from agent.core.loop import LoopObserver, run_tool_loop
from agent.core.schemas import IntentDecision, Plan, ReviewVerdict
from agent.core.structured import generate_structured
from agent.llm.base import LLMClient, Message, TokenUsage
from agent.persistence.telemetry import TelemetryLogger
from agent.persistence.transcript import TranscriptLogger
from agent.prompts.orchestrator import (
    INSPECT_SYSTEM_PROMPT,
    INTENT_SYSTEM_PROMPT,
    PLAN_SYSTEM_PROMPT,
    PROMPT_VERSION,
)
from agent.tools.files import list_files
from agent.tools.registry import ToolRegistry

MAX_INSPECT_TURNS = 6


def build_repo_map(project_root: Path, *, max_chars: int) -> tuple[str, bool]:
    """Return (repo_tree_text, is_empty) without an LLM call, ignoring .gitignore-only dirs."""
    listing = list_files(project_root, ".", max_chars=max_chars)
    if listing == "(no files found)" or listing.startswith("Error:"):
        return "(empty directory)", True
    entries = [line.strip() for line in listing.splitlines() if line.strip()]
    meaningful = [e for e in entries if e != ".gitignore"]
    if not meaningful:
        return "(empty directory)", True
    return "\n".join(entries), False


def classify_intent(
    *,
    user_message: str,
    client: LLMClient,
    question: str | None = None,
    project_brief: str = "",
    telemetry: TelemetryLogger | None = None,
    transcript: TranscriptLogger | None = None,
) -> tuple[IntentDecision, TokenUsage, float, int]:
    """Triage a user message or clarification answer before inspecting files."""
    parts: list[str] = []
    if project_brief:
        parts.append(f"## Persisted Project Context\n{project_brief}")
    if question:
        parts.append(f"Assistant asked:\n{question}\n\nUser replied:\n{user_message}")
    else:
        parts.append(f"User message:\n{user_message}")
    prompt = "\n\n".join(parts)
    return generate_structured(
        client=client,
        prompt=prompt,
        system_instruction=INTENT_SYSTEM_PROMPT,
        schema=IntentDecision,
        telemetry=telemetry,
        transcript=transcript,
        role="orchestrator",
        prompt_version=PROMPT_VERSION,
        stage="intent",
    )


def inspect_codebase(
    *,
    user_request: str,
    prior_summaries: list[str] | None,
    config: AgentConfig,
    client: LLMClient,
    read_tools: ToolRegistry,
    repo_map: str = "",
    project_brief: str = "",
    telemetry: TelemetryLogger | None = None,
    transcript: TranscriptLogger | None = None,
    observer: LoopObserver | None = None,
) -> tuple[str, TokenUsage, float, int]:
    """Run read-only codebase exploration before planning."""
    parts: list[str] = []
    if repo_map:
        parts.append(f"## Project File Tree (already listed — do not call list_files again)\n{repo_map}")
    if project_brief:
        parts.append(f"## Persisted Project Context\n{project_brief}")
    if prior_summaries:
        parts.append("Recent session work:\n" + "\n".join(f"- {s}" for s in prior_summaries))
    parts.append(f"User request:\n{user_request}")
    prompt = "\n\n".join(parts)

    result = run_tool_loop(
        messages=[Message(role="user", content=prompt)],
        client=client,
        tools=read_tools,
        system_instruction=INSPECT_SYSTEM_PROMPT,
        max_turns=min(config.max_tool_turns, MAX_INSPECT_TURNS),
        telemetry=telemetry,
        transcript=transcript,
        project_root=config.project_root,
        context_window=config.for_role("orchestrator").effective_context_window,
        micro_prune_threshold=config.micro_prune_threshold,
        compaction_threshold=config.compaction_threshold,
        role="orchestrator",
        stage="inspect",
        prompt_version=PROMPT_VERSION,
        observer=observer,
    )
    return result.final_text, result.usage, result.total_latency_ms, result.turns


def create_plan(
    *,
    user_request: str,
    inspection: str,
    prior_summaries: list[str] | None,
    client: LLMClient,
    repo_map: str = "",
    project_brief: str = "",
    skills_brief: str = "",
    request_kind: str = "new_task",
    telemetry: TelemetryLogger | None = None,
    transcript: TranscriptLogger | None = None,
) -> tuple[Plan, TokenUsage, float, int]:
    """Generate a Pydantic-validated Plan from request and codebase inspection."""
    parts = [f"## User Request ({request_kind})\n{user_request}"]
    if repo_map:
        parts.append(f"## Project File Tree\n{repo_map}")
    if project_brief:
        parts.append(f"## Persisted Project Context\n{project_brief}")
    if skills_brief:
        parts.append(f"## Domain Guidelines\n{skills_brief}")
    if prior_summaries:
        parts.append("## Recent Session Work\n" + "\n".join(f"- {s}" for s in prior_summaries))
    parts.append(f"## Codebase Inspection\n{inspection}")
    return _generate_plan(
        "\n\n".join(parts),
        client=client,
        telemetry=telemetry,
        transcript=transcript,
        stage="planning",
    )


def create_fix_plan(
    *,
    user_request: str,
    root_plan: Plan,
    completed: dict[str, str],
    verdict: ReviewVerdict,
    client: LLMClient,
    telemetry: TelemetryLogger | None = None,
    transcript: TranscriptLogger | None = None,
) -> tuple[Plan, TokenUsage, float, int]:
    """Generate targeted fix tasks (F1, F2, ...) after a final review rejection."""
    done = "\n".join(f"- **{tid}**: {s}" for tid, s in completed.items())
    prompt = (
        f"## Original Request\n{user_request}\n\n"
        f"## Objective\n{root_plan.objective}\n\n"
        f"## Completed Work\n{done}\n\n"
        f"## Final Review Rejection Feedback\n{format_review_feedback(verdict)}\n\n"
        "Generate a minimal set of targeted fix tasks (e.g., F1, F2) to resolve the issues."
    )
    return _generate_plan(
        prompt, client=client, telemetry=telemetry, transcript=transcript, stage="replanning"
    )


def repair_plan(
    *,
    invalid_plan: Plan,
    error_message: str,
    client: LLMClient,
    telemetry: TelemetryLogger | None = None,
    transcript: TranscriptLogger | None = None,
) -> tuple[Plan, TokenUsage, float, int]:
    """Ask the planner to fix an invalid plan (unknown dependency, cycle, or duplicate ID)."""
    prompt = (
        f"## Previous Invalid Plan\n{invalid_plan.model_dump_json(indent=2)}\n\n"
        f"## Validation Error\n{error_message}\n\n"
        "Return a corrected plan where every task has a unique ID (T1, T2, ...) and every "
        "dependency references only an earlier task ID defined in this plan (or [] if none)."
    )
    return _generate_plan(
        prompt, client=client, telemetry=telemetry, transcript=transcript, stage="plan_repair"
    )


def _generate_plan(
    prompt: str,
    *,
    client: LLMClient,
    telemetry: TelemetryLogger | None,
    transcript: TranscriptLogger | None = None,
    stage: str,
) -> tuple[Plan, TokenUsage, float, int]:
    return generate_structured(
        client=client,
        prompt=prompt,
        system_instruction=PLAN_SYSTEM_PROMPT,
        schema=Plan,
        telemetry=telemetry,
        transcript=transcript,
        role="orchestrator",
        prompt_version=PROMPT_VERSION,
        stage=stage,
    )
