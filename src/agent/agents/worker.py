"""Generic Worker agent executing one task at a time with a fresh context."""

from __future__ import annotations

from agent.config import AgentConfig
from agent.core.loop import LoopObserver, run_tool_loop
from agent.core.schemas import Plan, TaskResult, TaskSpec
from agent.llm.base import LLMClient, Message
from agent.persistence.telemetry import TelemetryLogger
from agent.prompts.worker import PROMPT_VERSION, WORKER_SYSTEM_PROMPT
from agent.tools.registry import ToolRegistry, build_toolset


def _build_task_prompt(
    task: TaskSpec,
    plan: Plan,
    completed_summaries: dict[str, str],
    feedback: str | None = None,
    project_brief: str = "",
) -> str:
    """Build a self-contained prompt for a fresh-context worker execution."""
    sections = [
        f"## Objective\n{plan.objective}",
        f"## Assigned Task ({task.id})\n{task.description}",
    ]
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
        tools: ToolRegistry | None = None,
        telemetry: TelemetryLogger | None = None,
        observer: LoopObserver | None = None,
    ) -> None:
        self._config = config
        self._client = client
        self._tools = tools or build_toolset("worker", config.project_root, config)
        self._telemetry = telemetry
        self._observer = observer

    def execute_task(
        self,
        task: TaskSpec,
        plan: Plan,
        completed_summaries: dict[str, str],
        *,
        feedback: str | None = None,
        project_brief: str = "",
    ) -> TaskResult:
        """Run one task with a brand-new message history."""
        prompt = _build_task_prompt(
            task, plan, completed_summaries, feedback=feedback, project_brief=project_brief
        )
        messages = [Message(role="user", content=prompt)]
        loop_result = run_tool_loop(
            messages=messages,
            client=self._client,
            tools=self._tools,
            system_instruction=WORKER_SYSTEM_PROMPT,
            max_turns=self._config.max_tool_turns,
            telemetry=self._telemetry,
            prompt_version=PROMPT_VERSION,
            observer=self._observer,
        )
        return TaskResult(
            task_id=task.id,
            success=not loop_result.exhausted,
            summary=loop_result.final_text,
            turns=loop_result.turns,
            tool_calls_made=loop_result.tool_calls_made,
            usage=loop_result.usage,
            estimated_cost_usd=loop_result.estimated_cost_usd,
            latency_ms=loop_result.total_latency_ms,
        )
