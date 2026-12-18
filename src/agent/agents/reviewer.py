"""Independent Reviewer agent for task-level and final acceptance verification."""

from __future__ import annotations

from agent.config import AgentConfig
from agent.core.loop import LoopObserver, run_tool_loop
from agent.core.schemas import Plan, ReviewVerdict, TaskSpec, add_usage
from agent.llm.base import LLMClient, Message, TokenUsage
from agent.persistence.telemetry import TelemetryLogger
from agent.prompts.reviewer import (
    FINAL_VERDICT_SYSTEM_PROMPT,
    PROMPT_VERSION,
    REVIEW_INSPECT_SYSTEM_PROMPT,
    TASK_VERDICT_SYSTEM_PROMPT,
)
from agent.tools.registry import ToolRegistry, build_toolset

MAX_REVIEW_TURNS = 8


def format_review_feedback(verdict: ReviewVerdict) -> str:
    """Format a rejected ReviewVerdict into actionable instructions."""
    lines: list[str] = []
    if verdict.summary:
        lines.append(verdict.summary)
    if verdict.issues:
        lines.append("Issues:")
        lines.extend(f"- [{issue.severity}] {issue.description}" for issue in verdict.issues)
    if verdict.suggested_actions:
        lines.append("Suggested actions:")
        lines.extend(f"- {action}" for action in verdict.suggested_actions)
    return "\n".join(lines) if lines else "Review rejected without specific details."


class ReviewerAgent:
    """Validates worker outputs using read-only file tools and command execution."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        client: LLMClient,
        tools: ToolRegistry | None = None,
        telemetry: TelemetryLogger | None = None,
        observer: LoopObserver | None = None,
    ) -> None:
        self._config = config
        self._client = client
        self._tools = tools or build_toolset("reviewer", config.project_root, config)
        self._telemetry = telemetry
        self._observer = observer

    def review_task(
        self,
        task: TaskSpec,
        plan: Plan,
        worker_summary: str,
    ) -> tuple[ReviewVerdict, TokenUsage, float]:
        """Inspect and verify a single completed worker task."""
        criteria = "\n".join(f"- {c}" for c in plan.acceptance_criteria) or "(none)"
        brief = (
            f"## Objective\n{plan.objective}\n\n"
            f"## Task ({task.id})\n{task.description}\n\n"
            f"## Acceptance Criteria\n{criteria}\n\n"
            f"## Worker Summary\n{worker_summary}\n\n"
            "Inspect the relevant files and run applicable tests/checks."
        )
        return self._run_review(
            brief=brief,
            verdict_system_prompt=TASK_VERDICT_SYSTEM_PROMPT,
            stage=f"task_review:{task.id}",
        )

    def review_final(
        self,
        user_request: str,
        plan: Plan,
        completed_summaries: dict[str, str],
    ) -> tuple[ReviewVerdict, TokenUsage, float]:
        """Verify the entire completed implementation against acceptance criteria."""
        criteria = "\n".join(f"- {c}" for c in plan.acceptance_criteria) or "(none)"
        work = "\n".join(f"- **{tid}**: {s}" for tid, s in completed_summaries.items())
        brief = (
            f"## Original User Request\n{user_request}\n\n"
            f"## Objective\n{plan.objective}\n\n"
            f"## Acceptance Criteria\n{criteria}\n\n"
            f"## Completed Tasks\n{work}\n\n"
            "Inspect the implementation, run full tests/builds, and verify every criterion."
        )
        return self._run_review(
            brief=brief,
            verdict_system_prompt=FINAL_VERDICT_SYSTEM_PROMPT,
            stage="final_review",
        )

    def _run_review(
        self,
        *,
        brief: str,
        verdict_system_prompt: str,
        stage: str,
    ) -> tuple[ReviewVerdict, TokenUsage, float]:
        """Step 1: inspect with read-only + shell tools. Step 2: produce ReviewVerdict."""
        inspect = run_tool_loop(
            messages=[Message(role="user", content=brief)],
            client=self._client,
            tools=self._tools,
            system_instruction=REVIEW_INSPECT_SYSTEM_PROMPT,
            max_turns=min(self._config.max_tool_turns, MAX_REVIEW_TURNS),
            telemetry=self._telemetry,
            prompt_version=PROMPT_VERSION,
            observer=self._observer,
        )
        verdict_prompt = f"{brief}\n\n## Inspection Findings\n{inspect.final_text}"
        response = self._client.generate(
            [Message(role="user", content=verdict_prompt)],
            system_instruction=verdict_system_prompt,
            response_schema=ReviewVerdict,
        )
        if self._telemetry:
            self._telemetry.log_llm_call(
                response,
                prompt_version=PROMPT_VERSION,
                metadata={"stage": stage},
            )
        verdict = (
            response.parsed
            if isinstance(response.parsed, ReviewVerdict)
            else ReviewVerdict.model_validate_json(response.text)
        )
        usage = add_usage(inspect.usage, response.usage)
        latency = round(inspect.total_latency_ms + response.latency_ms, 2)
        return verdict, usage, latency
