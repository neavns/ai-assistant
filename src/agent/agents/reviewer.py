"""Independent Reviewer agent for task-level and final acceptance verification."""

from __future__ import annotations

from agent.config import AgentConfig
from agent.core.loop import LoopObserver, run_tool_loop
from agent.core.schemas import Plan, ReviewVerdict, TaskSpec, add_usage
from agent.core.structured import generate_structured
from agent.llm.base import LLMClient, Message, TokenUsage
from agent.persistence.telemetry import TelemetryLogger
from agent.persistence.transcript import TranscriptLogger
from agent.prompts.reviewer import (
    FINAL_VERDICT_SYSTEM_PROMPT,
    PROMPT_VERSION,
    REVIEW_INSPECT_SYSTEM_PROMPT,
    TASK_VERDICT_SYSTEM_PROMPT,
)
from agent.tools.registry import ToolRegistry, build_toolset
from agent.tools.snapshot import DiffSummary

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
        transcript: TranscriptLogger | None = None,
        observer: LoopObserver | None = None,
    ) -> None:
        self._config = config
        self._client = client
        self._tools = tools or build_toolset("reviewer", config.project_root, config)
        self._telemetry = telemetry
        self._transcript = transcript
        self._observer = observer

    def review_task(
        self,
        task: TaskSpec,
        plan: Plan,
        worker_summary: str,
        *,
        user_request: str | None = None,
        final_check: bool = False,
        completed_task_ids: set[str] | None = None,
        diff_summary: DiffSummary | None = None,
        verify_output: str = "",
    ) -> tuple[ReviewVerdict, TokenUsage, float, int]:
        """Inspect and verify a single completed worker task."""
        criteria = "\n".join(f"- {c}" for c in plan.acceptance_criteria) or "(none)"
        req_section = f"## Original User Request\n{user_request}\n\n" if user_request else ""
        done_ids = completed_task_ids or set()
        later_tasks = [t for t in plan.tasks if t.id != task.id and t.id not in done_ids]
        later_section = ""
        if later_tasks and not final_check:
            later_lines = "\n".join(f"- **{t.id}**: {t.description}" for t in later_tasks)
            later_section = (
                f"\n\n## Remaining Plan Tasks (handled later — do NOT reject {task.id} for these)\n"
                f"{later_lines}"
            )
        criteria_heading = (
            "## Acceptance Criteria"
            if final_check or not later_tasks
            else "## Overall Plan Acceptance Criteria (spans all tasks — only verify what applies to this task)"
        )
        contract_section = ""
        if plan.shared_contract:
            contract = "\n".join(f"- {c}" for c in plan.shared_contract)
            contract_section = f"\n\n## Shared Interface Contract\n{contract}"
        brief = (
            f"{req_section}"
            f"## Objective\n{plan.objective}\n\n"
            f"## Assigned Task to Verify ({task.id})\n{task.description}"
            f"{contract_section}"
            f"{later_section}\n\n"
            f"{criteria_heading}\n{criteria}\n\n"
            f"## Worker Summary\n{worker_summary}"
        )
        return self._run_review(
            brief=brief,
            verdict_system_prompt=(
                FINAL_VERDICT_SYSTEM_PROMPT if final_check else TASK_VERDICT_SYSTEM_PROMPT
            ),
            stage=f"task_review:{task.id}",
            diff_summary=diff_summary,
            verify_output=verify_output,
        )

    def review_final(
        self,
        user_request: str,
        plan: Plan,
        completed_summaries: dict[str, str],
        *,
        diff_summary: DiffSummary | None = None,
        verify_output: str = "",
    ) -> tuple[ReviewVerdict, TokenUsage, float, int]:
        """Verify the entire completed implementation against acceptance criteria."""
        criteria = "\n".join(f"- {c}" for c in plan.acceptance_criteria) or "(none)"
        work = "\n".join(f"- **{tid}**: {s}" for tid, s in completed_summaries.items())
        contract_section = ""
        if plan.shared_contract:
            contract = "\n".join(f"- {c}" for c in plan.shared_contract)
            contract_section = f"\n\n## Shared Interface Contract\n{contract}"
        brief = (
            f"## Original User Request\n{user_request}\n\n"
            f"## Objective\n{plan.objective}"
            f"{contract_section}\n\n"
            f"## Acceptance Criteria\n{criteria}\n\n"
            f"## Completed Tasks\n{work}"
        )
        return self._run_review(
            brief=brief,
            verdict_system_prompt=FINAL_VERDICT_SYSTEM_PROMPT,
            stage="final_review",
            diff_summary=diff_summary,
            verify_output=verify_output,
        )

    def _run_review(
        self,
        *,
        brief: str,
        verdict_system_prompt: str,
        stage: str,
        diff_summary: DiffSummary | None = None,
        verify_output: str = "",
    ) -> tuple[ReviewVerdict, TokenUsage, float, int]:
        """Use 1-shot diff+verify review when full diff is available, else inspect via tools."""
        evidence_parts: list[str] = []
        if diff_summary is not None:
            evidence_parts.append(f"## Exact Unified Diff\n```diff\n{diff_summary.unified_diff}\n```")
        if verify_output:
            evidence_parts.append(f"## Deterministic Verification Output\n{verify_output}")
        evidence = "\n\n".join(evidence_parts)

        on_thought = self._observer.on_thought if self._observer else None
        # 1-shot diff-grounded path: skip multi-turn inspection when diff is complete
        if diff_summary is not None and not diff_summary.truncated:
            verdict_prompt = f"{brief}\n\n{evidence}" if evidence else brief
            return generate_structured(
                client=self._client,
                prompt=verdict_prompt,
                system_instruction=verdict_system_prompt,
                schema=ReviewVerdict,
                telemetry=self._telemetry,
                transcript=self._transcript,
                role="reviewer",
                prompt_version=PROMPT_VERSION,
                stage=stage,
                on_thought=on_thought,
            )

        inspect_prompt = (
            f"{brief}\n\n{evidence}\n\nInspect the relevant files and run applicable tests/checks."
            if evidence
            else f"{brief}\n\nInspect the relevant files and run applicable tests/checks."
        )
        inspect = run_tool_loop(
            messages=[Message(role="user", content=inspect_prompt)],
            client=self._client,
            tools=self._tools,
            system_instruction=REVIEW_INSPECT_SYSTEM_PROMPT,
            max_turns=min(self._config.max_tool_turns, MAX_REVIEW_TURNS),
            telemetry=self._telemetry,
            transcript=self._transcript,
            project_root=self._config.project_root,
            context_window=self._config.effective_context_window,
            micro_prune_threshold=self._config.micro_prune_threshold,
            compaction_threshold=self._config.compaction_threshold,
            role="reviewer",
            stage=f"{stage}:inspect",
            prompt_version=PROMPT_VERSION,
            observer=self._observer,
        )
        verdict_parts = [brief]
        if diff_summary is not None and diff_summary.changed_files:
            changed = ", ".join(diff_summary.changed_files)
            verdict_parts.append(f"## Changed Files\n{changed}")
        if verify_output:
            verdict_parts.append(f"## Deterministic Verification Output\n{verify_output}")
        verdict_parts.append(f"## Inspection Findings\n{inspect.final_text}")
        verdict_prompt = "\n\n".join(verdict_parts)
        verdict, v_usage, v_latency, v_calls = generate_structured(
            client=self._client,
            prompt=verdict_prompt,
            system_instruction=verdict_system_prompt,
            schema=ReviewVerdict,
            telemetry=self._telemetry,
            transcript=self._transcript,
            role="reviewer",
            prompt_version=PROMPT_VERSION,
            stage=stage,
            on_thought=on_thought,
        )
        usage = add_usage(inspect.usage, v_usage)
        latency = round(inspect.total_latency_ms + v_latency, 2)
        llm_calls = inspect.turns + v_calls
        return verdict, usage, latency, llm_calls
