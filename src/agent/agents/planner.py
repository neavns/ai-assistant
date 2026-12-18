"""Read-only codebase inspection and structured Plan generation helpers."""

from __future__ import annotations

from agent.agents.reviewer import format_review_feedback
from agent.config import AgentConfig
from agent.core.loop import LoopObserver, run_tool_loop
from agent.core.schemas import IntentDecision, Plan, ReviewVerdict
from agent.llm.base import LLMClient, Message, TokenUsage
from agent.persistence.telemetry import TelemetryLogger
from agent.prompts.orchestrator import (
    INSPECT_SYSTEM_PROMPT,
    INTENT_SYSTEM_PROMPT,
    PLAN_SYSTEM_PROMPT,
    PROMPT_VERSION,
)
from agent.tools.registry import ToolRegistry

MAX_INSPECT_TURNS = 6


def classify_intent(
    *,
    user_message: str,
    client: LLMClient,
    question: str | None = None,
    telemetry: TelemetryLogger | None = None,
) -> tuple[IntentDecision, TokenUsage, float]:
    """Triage a user message or clarification answer before inspecting files."""
    prompt = (
        f"Assistant asked:\n{question}\n\nUser replied:\n{user_message}"
        if question
        else f"User message:\n{user_message}"
    )
    response = client.generate(
        [Message(role="user", content=prompt)],
        system_instruction=INTENT_SYSTEM_PROMPT,
        response_schema=IntentDecision,
    )
    if telemetry:
        telemetry.log_llm_call(
            response, prompt_version=PROMPT_VERSION, metadata={"stage": "intent"}
        )
    decision = (
        response.parsed
        if isinstance(response.parsed, IntentDecision)
        else IntentDecision.model_validate_json(response.text)
    )
    return decision, response.usage, response.latency_ms


def inspect_codebase(
    *,
    user_request: str,
    prior_summaries: list[str] | None,
    config: AgentConfig,
    client: LLMClient,
    read_tools: ToolRegistry,
    telemetry: TelemetryLogger | None = None,
    observer: LoopObserver | None = None,
) -> tuple[str, TokenUsage, float]:
    """Run read-only codebase exploration before planning."""
    prompt = f"User request:\n{user_request}"
    if prior_summaries:
        joined = "\n".join(f"- {s}" for s in prior_summaries)
        prompt = f"Recent session work:\n{joined}\n\n{prompt}"

    result = run_tool_loop(
        messages=[Message(role="user", content=prompt)],
        client=client,
        tools=read_tools,
        system_instruction=INSPECT_SYSTEM_PROMPT,
        max_turns=min(config.max_tool_turns, MAX_INSPECT_TURNS),
        telemetry=telemetry,
        prompt_version=PROMPT_VERSION,
        observer=observer,
    )
    return result.final_text, result.usage, result.total_latency_ms


def create_plan(
    *,
    user_request: str,
    inspection: str,
    prior_summaries: list[str] | None,
    client: LLMClient,
    telemetry: TelemetryLogger | None = None,
) -> tuple[Plan, TokenUsage, float]:
    """Generate a Pydantic-validated Plan from request and codebase inspection."""
    parts = [f"## User Request\n{user_request}"]
    if prior_summaries:
        parts.append("## Recent Session Work\n" + "\n".join(f"- {s}" for s in prior_summaries))
    parts.append(f"## Codebase Inspection\n{inspection}")
    return _generate_plan("\n\n".join(parts), client=client, telemetry=telemetry, stage="planning")


def create_fix_plan(
    *,
    user_request: str,
    root_plan: Plan,
    completed: dict[str, str],
    verdict: ReviewVerdict,
    client: LLMClient,
    telemetry: TelemetryLogger | None = None,
) -> tuple[Plan, TokenUsage, float]:
    """Generate targeted fix tasks (F1, F2, ...) after a final review rejection."""
    done = "\n".join(f"- **{tid}**: {s}" for tid, s in completed.items())
    prompt = (
        f"## Original Request\n{user_request}\n\n"
        f"## Objective\n{root_plan.objective}\n\n"
        f"## Completed Work\n{done}\n\n"
        f"## Final Review Rejection Feedback\n{format_review_feedback(verdict)}\n\n"
        "Generate a minimal set of targeted fix tasks (e.g., F1, F2) to resolve the issues."
    )
    return _generate_plan(prompt, client=client, telemetry=telemetry, stage="replanning")


def _generate_plan(
    prompt: str,
    *,
    client: LLMClient,
    telemetry: TelemetryLogger | None,
    stage: str,
) -> tuple[Plan, TokenUsage, float]:
    response = client.generate(
        [Message(role="user", content=prompt)],
        system_instruction=PLAN_SYSTEM_PROMPT,
        response_schema=Plan,
    )
    if telemetry:
        telemetry.log_llm_call(
            response, prompt_version=PROMPT_VERSION, metadata={"stage": stage}
        )
    plan = (
        response.parsed
        if isinstance(response.parsed, Plan)
        else Plan.model_validate_json(response.text)
    )
    return plan, response.usage, response.latency_ms
