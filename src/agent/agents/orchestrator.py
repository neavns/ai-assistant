"""Orchestrator agent: read-only inspection, structured planning, and delegation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from agent.agents.worker import WorkerAgent
from agent.config import AgentConfig
from agent.core.loop import LoopObserver, run_tool_loop
from agent.core.schemas import Plan, TaskResult, TaskSpec, WorkflowResult
from agent.core.state import InvalidPlanError, WorkflowMachine, WorkflowState
from agent.llm.base import LLMClient, Message, TokenUsage
from agent.persistence.telemetry import TelemetryLogger
from agent.prompts.orchestrator import (
    INSPECT_SYSTEM_PROMPT,
    PLAN_SYSTEM_PROMPT,
    PROMPT_VERSION,
)
from agent.tools.registry import ToolRegistry, build_toolset

MAX_INSPECT_TURNS = 6
MAX_CLARIFICATION_ROUNDS = 2


class WorkflowObserver(LoopObserver, Protocol):
    """UI/progress callbacks for both orchestration stages and inner tool loops."""

    def on_state_change(self, state: WorkflowState, detail: str = "") -> None: ...
    def on_plan_created(self, plan: Plan) -> None: ...
    def on_task_start(self, task: TaskSpec, index: int, total: int) -> None: ...
    def on_task_end(self, task: TaskSpec, result: TaskResult) -> None: ...


class OrchestratorAgent:
    """Coordinates understanding, structured planning, and sequential worker delegation."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        client: LLMClient,
        worker: WorkerAgent,
        read_tools: ToolRegistry | None = None,
        telemetry: TelemetryLogger | None = None,
        observer: WorkflowObserver | None = None,
    ) -> None:
        self._config = config
        self._client = client
        self._worker = worker
        self._read_tools = read_tools or build_toolset(
            "orchestrator", config.project_root, config
        )
        self._telemetry = telemetry
        self._observer = observer

    def run(
        self,
        user_request: str,
        *,
        prior_summaries: list[str] | None = None,
        clarification_provider: Callable[[str], str | None] | None = None,
    ) -> WorkflowResult:
        """Execute a full UNDERSTANDING -> PLANNING -> EXECUTING workflow."""
        machine = WorkflowMachine()
        total_usage = TokenUsage()
        total_latency_ms = 0.0
        request_text = user_request
        plan: Plan | None = None

        for _ in range(MAX_CLARIFICATION_ROUNDS + 1):
            self._set_state(machine, WorkflowState.UNDERSTANDING, "Inspecting project...")
            inspection, u1, l1 = self._inspect_codebase(request_text, prior_summaries)
            total_usage = _add_usage(total_usage, u1)
            total_latency_ms += l1

            self._set_state(machine, WorkflowState.PLANNING, "Generating structured plan...")
            plan, u2, l2 = self._create_plan(request_text, inspection, prior_summaries)
            total_usage = _add_usage(total_usage, u2)
            total_latency_ms += l2

            if not plan.needs_clarification:
                break

            question = plan.clarification_question or "Could you clarify your request?"
            self._set_state(machine, WorkflowState.NEEDS_CLARIFICATION, question)
            answer = clarification_provider(question) if clarification_provider else None
            if not answer:
                self._set_state(machine, WorkflowState.CANCELLED, "Clarification cancelled.")
                return WorkflowResult(
                    state=machine.state,
                    objective=plan.objective,
                    plan=plan,
                    summary=f"Cancelled: {question}",
                    usage=total_usage,
                    total_latency_ms=round(total_latency_ms, 2),
                )
            request_text = f"{request_text}\n\nUser clarification: {answer}"

        assert plan is not None
        if not plan.tasks:
            self._set_state(machine, WorkflowState.COMPLETED, "No tasks required.")
            return WorkflowResult(
                state=machine.state,
                objective=plan.objective,
                plan=plan,
                summary=plan.objective,
                usage=total_usage,
                total_latency_ms=round(total_latency_ms, 2),
            )

        return self._execute_plan(machine, plan, total_usage, total_latency_ms)

    def _inspect_codebase(
        self,
        user_request: str,
        prior_summaries: list[str] | None,
    ) -> tuple[str, TokenUsage, float]:
        """Run read-only codebase exploration before planning."""
        prompt = f"User request:\n{user_request}"
        if prior_summaries:
            joined = "\n".join(f"- {s}" for s in prior_summaries)
            prompt = f"Recent session work:\n{joined}\n\n{prompt}"

        result = run_tool_loop(
            messages=[Message(role="user", content=prompt)],
            client=self._client,
            tools=self._read_tools,
            system_instruction=INSPECT_SYSTEM_PROMPT,
            max_turns=min(self._config.max_tool_turns, MAX_INSPECT_TURNS),
            telemetry=self._telemetry,
            prompt_version=PROMPT_VERSION,
            observer=self._observer,
        )
        return result.final_text, result.usage, result.total_latency_ms

    def _create_plan(
        self,
        user_request: str,
        inspection_summary: str,
        prior_summaries: list[str] | None,
    ) -> tuple[Plan, TokenUsage, float]:
        """Generate a Pydantic-validated Plan from the request and inspection."""
        parts = [f"## User Request\n{user_request}"]
        if prior_summaries:
            joined = "\n".join(f"- {s}" for s in prior_summaries)
            parts.append(f"## Recent Session Work\n{joined}")
        parts.append(f"## Codebase Inspection\n{inspection_summary}")

        response = self._client.generate(
            [Message(role="user", content="\n\n".join(parts))],
            system_instruction=PLAN_SYSTEM_PROMPT,
            response_schema=Plan,
        )
        if self._telemetry:
            self._telemetry.log_llm_call(
                response,
                prompt_version=PROMPT_VERSION,
                metadata={"stage": "planning"},
            )
        plan = (
            response.parsed
            if isinstance(response.parsed, Plan)
            else Plan.model_validate_json(response.text)
        )
        return plan, response.usage, response.latency_ms

    def _execute_plan(
        self,
        machine: WorkflowMachine,
        plan: Plan,
        total_usage: TokenUsage,
        total_latency_ms: float,
    ) -> WorkflowResult:
        """Validate the plan and execute ready tasks sequentially via WorkerAgent."""
        try:
            machine.load_plan(plan)
        except InvalidPlanError as exc:
            self._set_state(machine, WorkflowState.FAILED, str(exc))
            return WorkflowResult(
                state=machine.state,
                objective=plan.objective,
                plan=plan,
                summary=f"Invalid plan: {exc}",
                usage=total_usage,
                total_latency_ms=round(total_latency_ms, 2),
            )

        if self._observer:
            self._observer.on_plan_created(plan)

        task_results: list[TaskResult] = []
        total_tasks = len(plan.tasks)
        completed_count = 0

        while (task := machine.next_ready_task()) is not None:
            completed_count += 1
            self._set_state(machine, WorkflowState.EXECUTING, f"{task.id}: {task.description}")
            machine.mark_in_progress(task.id)
            if self._observer:
                self._observer.on_task_start(task, completed_count, total_tasks)

            result = self._worker.execute_task(task, plan, machine.completed_summaries)
            task_results.append(result)
            total_usage = _add_usage(total_usage, result.usage)
            total_latency_ms += result.latency_ms
            if self._observer:
                self._observer.on_task_end(task, result)

            if not result.success:
                machine.mark_failed(task.id)
                self._set_state(machine, WorkflowState.FAILED, f"Task {task.id} failed.")
                return WorkflowResult(
                    state=machine.state,
                    objective=plan.objective,
                    plan=plan,
                    task_results=task_results,
                    summary=f"Stopped: task {task.id} did not complete. {result.summary}",
                    usage=total_usage,
                    total_latency_ms=round(total_latency_ms, 2),
                )

            machine.mark_completed(task.id, result.summary)
            self._set_state(machine, WorkflowState.NEXT_TASK, f"Finished {task.id}")

        self._set_state(machine, WorkflowState.COMPLETED, "All tasks completed.")
        summary = "\n".join(
            f"- **{tr.task_id}**: {tr.summary}" for tr in task_results
        )
        return WorkflowResult(
            state=machine.state,
            objective=plan.objective,
            plan=plan,
            task_results=task_results,
            summary=summary,
            usage=total_usage,
            total_latency_ms=round(total_latency_ms, 2),
        )

    def _set_state(
        self, machine: WorkflowMachine, state: WorkflowState, detail: str
    ) -> None:
        machine.transition(state)
        if self._observer:
            self._observer.on_state_change(state, detail)


def _add_usage(a: TokenUsage, b: TokenUsage) -> TokenUsage:
    return TokenUsage(
        input_tokens=a.input_tokens + b.input_tokens,
        output_tokens=a.output_tokens + b.output_tokens,
        total_tokens=a.total_tokens + b.total_tokens,
    )
