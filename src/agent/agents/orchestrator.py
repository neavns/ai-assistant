"""Orchestrator agent: coordinates planning, worker delegation, and review loops."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from agent.agents.planner import (
    classify_intent,
    create_fix_plan,
    create_plan,
    inspect_codebase,
    repair_plan,
)
from agent.agents.reviewer import ReviewerAgent, format_review_feedback
from agent.agents.worker import WorkerAgent
from agent.config import AgentConfig
from agent.core.loop import LoopObserver
from agent.core.schemas import (
    Plan,
    ReviewVerdict,
    TaskResult,
    TaskSpec,
    WorkflowResult,
    add_usage,
)
from agent.core.state import InvalidPlanError, WorkflowMachine, WorkflowState
from agent.llm.base import LLMClient, TokenUsage
from agent.persistence.store import ProjectStore
from agent.persistence.telemetry import TelemetryLogger, estimate_cost_usd
from agent.tools.registry import ToolRegistry, build_toolset

MAX_CLARIFICATION_ROUNDS = 2


class WorkflowObserver(LoopObserver, Protocol):
    """UI/progress callbacks for orchestration stages, reviews, and inner tool loops."""

    def on_state_change(self, state: WorkflowState, detail: str = "") -> None: ...
    def on_plan_created(self, plan: Plan) -> None: ...
    def on_task_start(self, task: TaskSpec, index: int, total: int) -> None: ...
    def on_task_end(self, task: TaskSpec, result: TaskResult) -> None: ...
    def on_review_verdict(self, scope: str, verdict: ReviewVerdict) -> None: ...


class OrchestratorAgent:
    """Coordinates understanding, planning, worker delegation, and review loops."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        client: LLMClient,
        worker: WorkerAgent,
        reviewer: ReviewerAgent | None = None,
        read_tools: ToolRegistry | None = None,
        store: ProjectStore | None = None,
        telemetry: TelemetryLogger | None = None,
        observer: WorkflowObserver | None = None,
    ) -> None:
        self._config = config
        self._client = client
        self._worker = worker
        self._reviewer = reviewer
        self._read_tools = read_tools or build_toolset(
            "orchestrator", config.project_root, config
        )
        self._store = store
        self._telemetry = telemetry
        self._observer = observer

    def run(
        self,
        user_request: str,
        *,
        prior_summaries: list[str] | None = None,
        clarification_provider: Callable[[str], str | None] | None = None,
    ) -> WorkflowResult:
        """Execute UNDERSTANDING -> PLANNING -> EXECUTING -> REVIEW -> COMPLETED."""
        machine = WorkflowMachine()
        total_usage = TokenUsage()
        total_latency = 0.0
        request_text = user_request
        project_brief = self._store.format_context_brief() if self._store else ""

        self._set_state(machine, WorkflowState.UNDERSTANDING, "Understanding request...")
        decision, u0, l0 = classify_intent(
            user_message=request_text,
            client=self._client,
            project_brief=project_brief,
            telemetry=self._telemetry,
        )
        total_usage, total_latency = add_usage(total_usage, u0), total_latency + l0
        if decision.action != "proceed":
            return self._finish_early(machine, decision.action, decision.reply, total_usage, total_latency)

        inspection, u1, l1 = inspect_codebase(
            user_request=request_text, prior_summaries=prior_summaries,
            config=self._config, client=self._client, read_tools=self._read_tools,
            project_brief=project_brief, telemetry=self._telemetry, observer=self._observer,
        )
        total_usage, total_latency = add_usage(total_usage, u1), total_latency + l1

        plan: Plan | None = None
        for _ in range(MAX_CLARIFICATION_ROUNDS + 1):
            self._set_state(machine, WorkflowState.PLANNING, "Generating structured plan...")
            plan, u2, l2 = create_plan(
                user_request=request_text, inspection=inspection,
                prior_summaries=prior_summaries, client=self._client,
                project_brief=project_brief, request_kind=decision.request_kind,
                telemetry=self._telemetry,
            )
            total_usage, total_latency = add_usage(total_usage, u2), total_latency + l2

            if not plan.needs_clarification:
                break
            question = plan.clarification_question or "Could you clarify your request?"
            self._set_state(machine, WorkflowState.NEEDS_CLARIFICATION, question)
            answer = clarification_provider(question) if clarification_provider else None
            if not answer:
                return self._finish_early(
                    machine, "cancel", f"Cancelled: {question}", total_usage, total_latency, plan=plan
                )
            reply_decision, u3, l3 = classify_intent(
                user_message=answer, question=question,
                client=self._client, telemetry=self._telemetry,
            )
            total_usage, total_latency = add_usage(total_usage, u3), total_latency + l3
            if reply_decision.action != "proceed":
                return self._finish_early(
                    machine, reply_decision.action, reply_decision.reply,
                    total_usage, total_latency, plan=plan,
                )
            request_text = f"{request_text}\n\nUser clarification: {answer}"

        assert plan is not None
        if not plan.tasks:
            self._set_state(machine, WorkflowState.COMPLETED, "No tasks required.")
            return WorkflowResult(
                state=machine.state, objective=plan.objective, plan=plan,
                summary=plan.objective, usage=total_usage,
                total_latency_ms=round(total_latency, 2),
            )
        result = self._run_execution_and_review(
            machine, request_text, plan, total_usage, total_latency, project_brief
        )
        result.estimated_cost_usd = estimate_cost_usd(
            self._config.model, result.usage.input_tokens, result.usage.output_tokens
        )
        self._persist_outcome(user_request, result)
        return result

    def _run_execution_and_review(
        self,
        machine: WorkflowMachine,
        user_request: str,
        root_plan: Plan,
        total_usage: TokenUsage,
        total_latency: float,
        project_brief: str,
    ) -> WorkflowResult:
        """Execute tasks with task-level review, then run final acceptance review."""
        current_plan = root_plan
        all_results: list[TaskResult] = []
        preserve = False

        while True:
            try:
                machine.load_plan(current_plan, preserve_summaries=preserve)
            except InvalidPlanError as first_err:
                current_plan, u_rep, l_rep = repair_plan(
                    invalid_plan=current_plan,
                    error_message=str(first_err),
                    client=self._client,
                    telemetry=self._telemetry,
                )
                total_usage, total_latency = add_usage(total_usage, u_rep), total_latency + l_rep
                try:
                    machine.load_plan(current_plan, preserve_summaries=preserve)
                except InvalidPlanError as exc:
                    self._set_state(machine, WorkflowState.FAILED, str(exc))
                    return WorkflowResult(
                        state=machine.state, objective=root_plan.objective, plan=current_plan,
                        task_results=all_results, summary=f"Invalid plan: {exc}",
                        usage=total_usage, total_latency_ms=round(total_latency, 2),
                    )
            if self._observer:
                self._observer.on_plan_created(current_plan)

            ok, total_usage, total_latency, failed_msg = self._run_plan_tasks(
                machine, current_plan, all_results, total_usage, total_latency, project_brief
            )
            if not ok:
                return WorkflowResult(
                    state=machine.state, objective=root_plan.objective, plan=root_plan,
                    task_results=all_results, summary=failed_msg,
                    usage=total_usage, total_latency_ms=round(total_latency, 2),
                )
            if self._reviewer is None:
                self._set_state(machine, WorkflowState.COMPLETED, "All tasks completed.")
                return self._completed_result(
                    machine, root_plan, all_results, None, total_usage, total_latency
                )

            self._set_state(machine, WorkflowState.FINAL_REVIEW, "Verifying acceptance criteria...")
            verdict, u_fin, l_fin = self._reviewer.review_final(
                user_request, root_plan, machine.completed_summaries
            )
            total_usage, total_latency = add_usage(total_usage, u_fin), total_latency + l_fin
            if self._observer:
                self._observer.on_review_verdict("final", verdict)
            if verdict.approved:
                self._set_state(machine, WorkflowState.COMPLETED, "Final review approved.")
                return self._completed_result(
                    machine, root_plan, all_results, verdict, total_usage, total_latency
                )

            if not machine.can_retry_final_review(self._config.final_review_retry_limit):
                self._set_state(machine, WorkflowState.FAILED, "Final review rejected.")
                return WorkflowResult(
                    state=machine.state, objective=root_plan.objective, plan=root_plan,
                    task_results=all_results, final_review=verdict,
                    summary=f"Final review failed:\n{format_review_feedback(verdict)}",
                    usage=total_usage, total_latency_ms=round(total_latency, 2),
                )

            retry_num = machine.record_final_review_retry()
            self._set_state(
                machine, WorkflowState.PLANNING,
                f"Replanning fixes (retry {retry_num}/{self._config.final_review_retry_limit})...",
            )
            current_plan, u_fix, l_fix = create_fix_plan(
                user_request=user_request, root_plan=root_plan,
                completed=machine.completed_summaries, verdict=verdict,
                client=self._client, telemetry=self._telemetry,
            )
            total_usage, total_latency = add_usage(total_usage, u_fix), total_latency + l_fix
            preserve = True

    def _run_plan_tasks(
        self, machine: WorkflowMachine, plan: Plan, all_results: list[TaskResult],
        total_usage: TokenUsage, total_latency: float, project_brief: str,
    ) -> tuple[bool, TokenUsage, float, str]:
        """Run all tasks in plan sequentially, with optional task-level review/rework."""
        total_tasks = len(plan.tasks)
        idx = 0
        while (task := machine.next_ready_task()) is not None:
            idx += 1
            self._set_state(machine, WorkflowState.EXECUTING, f"{task.id}: {task.description}")
            machine.mark_in_progress(task.id)
            if self._observer:
                self._observer.on_task_start(task, idx, total_tasks)

            result, u_task, l_task = self._execute_and_review_task(
                machine, task, plan, project_brief
            )
            all_results.append(result)
            total_usage, total_latency = add_usage(total_usage, u_task), total_latency + l_task
            if self._observer:
                self._observer.on_task_end(task, result)

            if not result.success:
                machine.mark_failed(task.id)
                self._set_state(machine, WorkflowState.FAILED, f"Task {task.id} failed.")
                return False, total_usage, total_latency, (
                    f"Stopped: task {task.id} failed. {result.summary}"
                )
            machine.mark_completed(task.id, result.summary)
            self._set_state(machine, WorkflowState.NEXT_TASK, f"Finished {task.id}")
        return True, total_usage, total_latency, ""

    def _execute_and_review_task(
        self, machine: WorkflowMachine, task: TaskSpec, plan: Plan, project_brief: str
    ) -> tuple[TaskResult, TokenUsage, float]:
        """Run worker on a task, then run Reviewer + rework loop if reviewer is configured."""
        result = self._worker.execute_task(
            task, plan, machine.completed_summaries, project_brief=project_brief
        )
        usage, latency = result.usage, result.latency_ms
        if not result.success or self._reviewer is None:
            return result, usage, latency

        while True:
            self._set_state(machine, WorkflowState.TASK_REVIEW, f"Reviewing {task.id}...")
            verdict, u_rev, l_rev = self._reviewer.review_task(task, plan, result.summary)
            usage, latency = add_usage(usage, u_rev), latency + l_rev
            result.review_verdict = verdict
            if self._observer:
                self._observer.on_review_verdict(task.id, verdict)
            if verdict.approved:
                return result, usage, latency

            if not machine.can_retry_task(task.id, self._config.task_retry_limit):
                result.success = False
                result.summary = (
                    f"Rejected after {result.attempts} attempt(s):\n"
                    f"{format_review_feedback(verdict)}"
                )
                return result, usage, latency

            retry = machine.record_task_retry(task.id)
            self._set_state(
                machine, WorkflowState.REWORK,
                f"Reworking {task.id} (retry {retry}/{self._config.task_retry_limit})...",
            )
            rework = self._worker.execute_task(
                task, plan, machine.completed_summaries,
                feedback=format_review_feedback(verdict),
                project_brief=project_brief,
            )
            usage, latency = add_usage(usage, rework.usage), latency + rework.latency_ms
            result.attempts += 1
            result.turns += rework.turns
            result.tool_calls_made += rework.tool_calls_made
            result.summary = rework.summary
            result.usage, result.latency_ms = usage, round(latency, 2)
            result.estimated_cost_usd = estimate_cost_usd(
                self._config.model, usage.input_tokens, usage.output_tokens
            )
            if not rework.success:
                result.success = False
                return result, usage, latency

    def _completed_result(
        self, machine: WorkflowMachine, plan: Plan, results: list[TaskResult],
        final_review: ReviewVerdict | None, usage: TokenUsage, latency: float,
    ) -> WorkflowResult:
        summary = "\n".join(f"- **{tr.task_id}**: {tr.summary}" for tr in results)
        return WorkflowResult(
            state=machine.state, objective=plan.objective, plan=plan,
            task_results=results, final_review=final_review, summary=summary,
            usage=usage, total_latency_ms=round(latency, 2),
        )

    def _finish_early(
        self, machine: WorkflowMachine, action: str, reply: str,
        usage: TokenUsage, latency: float, *, plan: Plan | None = None,
    ) -> WorkflowResult:
        state = WorkflowState.CANCELLED if action == "cancel" else WorkflowState.COMPLETED
        summary = reply or ("No further action needed." if action == "cancel" else "Done.")
        self._set_state(machine, state, summary)
        return WorkflowResult(
            state=machine.state, objective=plan.objective if plan else "",
            plan=plan, summary=summary, usage=usage,
            estimated_cost_usd=estimate_cost_usd(
                self._config.model, usage.input_tokens, usage.output_tokens
            ),
            total_latency_ms=round(latency, 2),
        )

    def _persist_outcome(self, user_request: str, result: WorkflowResult) -> None:
        if self._store is None:
            return
        self._store.record_workflow_run(user_request, result)
        self._store.update_from_workflow(user_request, result)

    def _set_state(self, machine: WorkflowMachine, state: WorkflowState, detail: str) -> None:
        machine.transition(state)
        if self._observer:
            self._observer.on_state_change(state, detail)
