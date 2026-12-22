"""Generic Worker agent executing one task at a time with a fresh context."""

from __future__ import annotations

from agent.config import AgentConfig
from agent.core.loop import LoopObserver, run_tool_loop
from agent.core.schemas import Plan, TaskResult, TaskSpec
from agent.llm.base import LLMClient, Message
from agent.persistence.telemetry import TelemetryLogger
from agent.persistence.transcript import TranscriptLogger
from agent.prompts.worker import PROMPT_VERSION, WORKER_SYSTEM_PROMPT
from agent.tools.registry import ToolRegistry, build_toolset


def _build_task_prompt(
    task: TaskSpec,
    plan: Plan,
    completed_summaries: dict[str, str],
    feedback: str | None = None,
    project_brief: str = "",
    skills_brief: str = "",
) -> str:
    """Build a self-contained prompt for a fresh-context worker execution."""
    sections = [
        f"## Objective\n{plan.objective}",
        f"## Assigned Task ({task.id})\n{task.description}",
    ]
    if plan.shared_contract:
        contract = "\n".join(f"- {item}" for item in plan.shared_contract)
        sections.append(
            f"## Shared Interface Contract (MUST match exactly across all files)\n{contract}"
        )
    if skills_brief:
        sections.append(f"## Domain Checklist\n{skills_brief}")
    if project_brief:
        sections.append(
            "## Historical Project Context (background only — current task and actual files "
            f"on disk always take precedence)\n{project_brief}"
        )
    if plan.acceptance_criteria:
        criteria = "\n".join(f"- {item}" for item in plan.acceptance_criteria)
        sections.append(f"## Acceptance Criteria\n{criteria}")
    if completed_summaries:
        done_lines = "\n".join(
            f"- **{tid}**: {summary}" for tid, summary in completed_summaries.items()
        )
        sections.append(f"## Completed Tasks\n{done_lines}")
    later_tasks = [
        t for t in plan.tasks if t.id != task.id and t.id not in completed_summaries
    ]
    if later_tasks:
        later_lines = "\n".join(f"- **{t.id}**: {t.description}" for t in later_tasks)
        sections.append(
            f"## Later Tasks (out of scope for {task.id} — do NOT implement yet)\n{later_lines}"
        )
    if feedback:
        sections.append(f"## Reviewer Feedback to Address\n{feedback}")
    return "\n\n".join(sections)


class WorkerAgent:
    """Executes a single TaskSpec inside a fresh bounded tool-calling loop."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        client: LLMClient,
        compaction_client: LLMClient | None = None,
        tools: ToolRegistry | None = None,
        telemetry: TelemetryLogger | None = None,
        transcript: TranscriptLogger | None = None,
        observer: LoopObserver | None = None,
    ) -> None:
        self._config = config
        self._client = client
        self._compaction_client = compaction_client
        self._tools = tools or build_toolset("worker", config.project_root, config)
        self._telemetry = telemetry
        self._transcript = transcript
        self._observer = observer

    def execute_task(
        self,
        task: TaskSpec,
        plan: Plan,
        completed_summaries: dict[str, str],
        *,
        feedback: str | None = None,
        project_brief: str = "",
        skills_brief: str = "",
    ) -> TaskResult:
        """Run one task with a brand-new message history."""
        prompt = _build_task_prompt(
            task,
            plan,
            completed_summaries,
            feedback=feedback,
            project_brief=project_brief,
            skills_brief=skills_brief,
        )
        messages = [Message(role="user", content=prompt)]
        loop_result = run_tool_loop(
            messages=messages,
            client=self._client,
            tools=self._tools,
            system_instruction=WORKER_SYSTEM_PROMPT,
            max_turns=self._config.max_tool_turns,
            telemetry=self._telemetry,
            transcript=self._transcript,
            project_root=self._config.project_root,
            compaction_client=self._compaction_client,
            context_window=self._config.effective_context_window,
            micro_prune_threshold=self._config.micro_prune_threshold,
            compaction_threshold=self._config.compaction_threshold,
            role="worker",
            stage=f"worker:{task.id}",
            prompt_version=PROMPT_VERSION,
            observer=self._observer,
        )
        summary = loop_result.final_text.strip()
        if not summary:
            summary = _fallback_task_summary(task, loop_result.action_summary)
        return TaskResult(
            task_id=task.id,
            success=not loop_result.exhausted,
            summary=summary,
            turns=loop_result.turns,
            tool_calls_made=loop_result.tool_calls_made,
            usage=loop_result.usage,
            estimated_cost_usd=loop_result.estimated_cost_usd,
            latency_ms=loop_result.total_latency_ms,
            recent_actions=loop_result.action_summary,
            peak_context_load_pct=loop_result.peak_context_load_pct,
            compaction_count=loop_result.compaction_count,
            tokens_saved_by_compaction=loop_result.tokens_saved_by_compaction,
        )


def _fallback_task_summary(task: TaskSpec, action_summary: list[str]) -> str:
    """Build a concise summary when a model finishes with empty content (e.g. thought-only turn)."""
    modified: list[str] = []
    for line in action_summary:
        for tool in ("write_file(", "edit_file(", "replace_lines("):
            if tool in line:
                target = line.split(tool, 1)[1].split(")", 1)[0].strip()
                if target and target not in modified:
                    modified.append(target)
    if modified:
        return f"{task.description} (updated: {', '.join(modified)})"
    return task.description
