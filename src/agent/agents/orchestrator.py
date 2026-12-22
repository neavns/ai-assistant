"""Orchestrator agent: coordinates planning, worker delegation, and review loops."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from agent.agents.planner import (
    build_repo_map,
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
from agent.core.skills import format_skills_brief, select_skills
from agent.core.state import InvalidPlanError, WorkflowMachine, WorkflowState
from agent.llm.base import LLMClient, TokenUsage
from agent.persistence.store import ProjectStore
from agent.persistence.telemetry import TelemetryLogger, add_costs, estimate_cost_usd
from agent.persistence.transcript import TranscriptLogger
from agent.tools.registry import ToolRegistry, build_toolset
from agent.tools.snapshot import capture_snapshot, compute_diff, restore_snapshot
from agent.tools.verify import run_auto_verify

MAX_CLARIFICATION_ROUNDS = 2
DIFF_REVIEW_MAX_CHARS = 6_000


@dataclass
class _RunCounters:
    """Mutable per-run turn, LLM-call, and per-role cost counters scoped to one run."""

    turns: int = 0
    llm_calls: int = 0
    cost_usd: float | None = None

    def add(self, turns: int, llm_calls: int | None = None) -> None:
        self.turns += turns
        self.llm_calls += turns if llm_calls is None else llm_calls

    def add_role_cost(self, role_cfg: AgentConfig, usage: TokenUsage) -> None:
        cost = estimate_cost_usd(
            role_cfg.model,
            usage.input_tokens,
            usage.output_tokens,
            provider=role_cfg.provider,
        )
        self.cost_usd = add_costs(self.cost_usd, cost)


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
        transcript: TranscriptLogger | None = None,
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
        self._transcript = transcript
        self._observer = observer

    def run(
        self,
        user_request: str,
        *,
        prior_summaries: list[str] | None = None,
        clarification_provider: Callable[[str], str | None] | None = None,
        skip_intent: bool = False,
    ) -> WorkflowResult:
        """Execute UNDERSTANDING -> PLANNING -> EXECUTING -> REVIEW -> COMPLETED."""
        machine = WorkflowMachine()
        total_usage = TokenUsage()
        total_latency = 0.0
        counters = _RunCounters()
        request_text = user_request
        if self._transcript:
            self._transcript.log_user_message(user_request)
        project_brief = self._store.format_context_brief() if self._store else ""

        # Compute repo map before classify_intent so telemetry's .gitignore does not mask empty dirs.
        repo_map, repo_is_empty = build_repo_map(
            self._config.project_root, max_chars=self._config.max_output_chars
        )
        skills_brief = format_skills_brief(
            select_skills(
                user_request=request_text,
                repo_map=repo_map,
                project_root=self._config.project_root,
            )
        )

        self._set_state(machine, WorkflowState.UNDERSTANDING, "Understanding request...")
        request_kind = "follow_up" if project_brief else "new_task"
        if not skip_intent:
            decision, u0, l0, c0 = classify_intent(
                user_message=request_text,
                client=self._client,
                project_brief=project_brief,
                telemetry=self._telemetry,
                transcript=self._transcript,
            )
            counters.add(1, c0)
            counters.add_role_cost(self._config.for_role("orchestrator"), u0)
            total_usage, total_latency = add_usage(total_usage, u0), total_latency + l0
            if decision.action != "proceed":
                return self._finish_early(
                    machine, decision.action, decision.reply, total_usage, total_latency, counters=counters
                )
            request_kind = decision.request_kind

        if repo_is_empty:
            inspection = "Project directory is empty (new project)."
        else:
            inspection, u1, l1, inspect_turns = inspect_codebase(
                user_request=request_text, prior_summaries=prior_summaries,
                config=self._config, client=self._client, read_tools=self._read_tools,
                repo_map=repo_map, project_brief=project_brief,
                telemetry=self._telemetry, transcript=self._transcript, observer=self._observer,
            )
            counters.add(inspect_turns)
            counters.add_role_cost(self._config.for_role("orchestrator"), u1)
            total_usage, total_latency = add_usage(total_usage, u1), total_latency + l1

        plan: Plan | None = None
        for _ in range(MAX_CLARIFICATION_ROUNDS + 1):
            self._set_state(machine, WorkflowState.PLANNING, "Generating structured plan...")
            plan, u2, l2, c2 = create_plan(
                user_request=request_text, inspection=inspection,
                prior_summaries=prior_summaries, client=self._client,
                repo_map=repo_map, project_brief=project_brief, skills_brief=skills_brief,
                request_kind=request_kind, telemetry=self._telemetry, transcript=self._transcript,
            )
            counters.add(1, c2)
            counters.add_role_cost(self._config.for_role("orchestrator"), u2)
            total_usage, total_latency = add_usage(total_usage, u2), total_latency + l2

            if not plan.needs_clarification:
                break
            question = plan.clarification_question or "Could you clarify your request?"
            self._set_state(machine, WorkflowState.NEEDS_CLARIFICATION, question)
            answer = clarification_provider(question) if clarification_provider else None
            if not answer:
                return self._finish_early(
                    machine, "cancel", f"Cancelled: {question}", total_usage, total_latency,
                    plan=plan, counters=counters,
                )
            if self._transcript:
                self._transcript.log_user_message(answer, stage="clarification")
            reply_decision, u3, l3, c3 = classify_intent(
                user_message=answer, question=question,
                client=self._client, telemetry=self._telemetry, transcript=self._transcript,
            )
            counters.add(1, c3)
            counters.add_role_cost(self._config.for_role("orchestrator"), u3)
            total_usage, total_latency = add_usage(total_usage, u3), total_latency + l3
            if reply_decision.action != "proceed":
                return self._finish_early(
                    machine, reply_decision.action, reply_decision.reply,
                    total_usage, total_latency, plan=plan, counters=counters,
                )
            request_text = f"{request_text}\n\nUser clarification: {answer}"

        assert plan is not None
        if not plan.tasks:
            self._set_state(machine, WorkflowState.COMPLETED, "No tasks required.")
            no_task_result = WorkflowResult(
                state=machine.state, objective=plan.objective, plan=plan,
                summary=plan.objective, total_turns=counters.turns,
                total_llm_calls=counters.llm_calls, usage=total_usage,
                total_latency_ms=round(total_latency, 2),
            )
            if self._transcript:
                self._transcript.log_assistant_message(
                    no_task_result.summary, metadata={"state": no_task_result.state}
                )
            return no_task_result
        result = self._run_execution_and_review(
            machine, request_text, plan, total_usage, total_latency, project_brief, counters,
            skills_brief=skills_brief,
        )
        result.estimated_cost_usd = counters.cost_usd
        if result.task_results:
            result.peak_context_load_pct = max(
                (tr.peak_context_load_pct for tr in result.task_results), default=0.0
            )
            result.compaction_count = sum(tr.compaction_count for tr in result.task_results)
            result.tokens_saved_by_compaction = sum(
                tr.tokens_saved_by_compaction for tr in result.task_results
            )
        self._persist_outcome(user_request, result)
        if self._transcript:
            self._transcript.log_assistant_message(
                result.summary,
                metadata={"state": result.state, "objective": result.objective},
            )
        return result

    def _run_execution_and_review(
        self,
        machine: WorkflowMachine,
        user_request: str,
        root_plan: Plan,
        total_usage: TokenUsage,
        total_latency: float,
        project_brief: str,
        counters: _RunCounters,
        *,
        skills_brief: str = "",
    ) -> WorkflowResult:
        """Execute tasks with task-level review, then run final acceptance review."""
        workflow_snap = capture_snapshot(self._config.project_root)
        current_plan = root_plan
        all_results: list[TaskResult] = []
        preserve = False

        while True:
            try:
                machine.load_plan(current_plan, preserve_summaries=preserve)
            except InvalidPlanError as first_err:
                current_plan, u_rep, l_rep, c_rep = repair_plan(
                    invalid_plan=current_plan,
                    error_message=str(first_err),
                    client=self._client,
                    telemetry=self._telemetry,
                    transcript=self._transcript,
                )
                counters.add(1, c_rep)
                counters.add_role_cost(self._config.for_role("orchestrator"), u_rep)
                total_usage, total_latency = add_usage(total_usage, u_rep), total_latency + l_rep
                try:
                    machine.load_plan(current_plan, preserve_summaries=preserve)
                except InvalidPlanError as exc:
                    self._set_state(machine, WorkflowState.FAILED, str(exc))
                    return WorkflowResult(
                        state=machine.state, objective=root_plan.objective, plan=current_plan,
                        task_results=all_results, summary=f"Invalid plan: {exc}",
                        total_turns=counters.turns, total_llm_calls=counters.llm_calls,
                        usage=total_usage, total_latency_ms=round(total_latency, 2),
                    )
            if not preserve and self._store:
                self._store.clear_unfinished_run()
            if self._observer:
                self._observer.on_plan_created(current_plan)

            single_root_task = (not preserve) and len(current_plan.tasks) == 1
            ok, total_usage, total_latency, failed_msg = self._run_plan_tasks(
                machine, current_plan, all_results, total_usage, total_latency,
                project_brief, counters,
                user_request=user_request if single_root_task else None,
                final_check=single_root_task,
                skills_brief=skills_brief,
            )
            if not ok:
                return WorkflowResult(
                    state=machine.state, objective=root_plan.objective, plan=root_plan,
                    task_results=all_results, summary=failed_msg,
                    total_turns=counters.turns, total_llm_calls=counters.llm_calls,
                    usage=total_usage, total_latency_ms=round(total_latency, 2),
                )
            if self._reviewer is None:
                self._set_state(machine, WorkflowState.COMPLETED, "All tasks completed.")
                return self._completed_result(
                    machine, root_plan, all_results, None, total_usage, total_latency, counters
                )
            if single_root_task and all_results and all_results[-1].review_verdict and all_results[-1].review_verdict.approved:
                self._set_state(machine, WorkflowState.COMPLETED, "Single-task review approved.")
                return self._completed_result(
                    machine, root_plan, all_results, all_results[-1].review_verdict,
                    total_usage, total_latency, counters,
                )

            self._set_state(machine, WorkflowState.FINAL_REVIEW, "Verifying acceptance criteria...")
            final_diff = compute_diff(
                workflow_snap,
                self._config.project_root,
                max_chars=min(self._config.max_output_chars, DIFF_REVIEW_MAX_CHARS),
            )
            final_verify = run_auto_verify(
                self._config.project_root,
                final_diff.changed_files,
                timeout_seconds=self._config.command_timeout_seconds,
            )
            verdict, u_fin, l_fin, fin_calls = self._reviewer.review_final(
                user_request,
                root_plan,
                machine.completed_summaries,
                diff_summary=final_diff,
                verify_output=final_verify,
            )
            counters.add(fin_calls)
            counters.add_role_cost(self._config.for_role("reviewer"), u_fin)
            total_usage, total_latency = add_usage(total_usage, u_fin), total_latency + l_fin
            if self._observer:
                self._observer.on_review_verdict("final", verdict)
            if verdict.approved:
                self._set_state(machine, WorkflowState.COMPLETED, "Final review approved.")
                return self._completed_result(
                    machine, root_plan, all_results, verdict, total_usage, total_latency, counters
                )

            if not machine.can_retry_final_review(self._config.final_review_retry_limit):
                self._set_state(machine, WorkflowState.FAILED, "Final review rejected.")
                return WorkflowResult(
                    state=machine.state, objective=root_plan.objective, plan=root_plan,
                    task_results=all_results, final_review=verdict,
                    summary=f"Final review failed:\n{format_review_feedback(verdict)}",
                    total_turns=counters.turns, total_llm_calls=counters.llm_calls,
                    usage=total_usage, total_latency_ms=round(total_latency, 2),
                )

            retry_num = machine.record_final_review_retry()
            self._set_state(
                machine, WorkflowState.PLANNING,
                f"Replanning fixes (retry {retry_num}/{self._config.final_review_retry_limit})...",
            )
            current_plan, u_fix, l_fix, c_fix = create_fix_plan(
                user_request=user_request, root_plan=root_plan,
                completed=machine.completed_summaries, verdict=verdict,
                client=self._client, telemetry=self._telemetry, transcript=self._transcript,
            )
            counters.add(1, c_fix)
            counters.add_role_cost(self._config.for_role("orchestrator"), u_fix)
            total_usage, total_latency = add_usage(total_usage, u_fix), total_latency + l_fix
            preserve = True

    def _run_plan_tasks(
        self, machine: WorkflowMachine, plan: Plan, all_results: list[TaskResult],
        total_usage: TokenUsage, total_latency: float, project_brief: str,
        counters: _RunCounters,
        *,
        user_request: str | None = None,
        final_check: bool = False,
        skills_brief: str = "",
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
                machine, task, plan, project_brief, counters,
                user_request=user_request, final_check=final_check, skills_brief=skills_brief,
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
        self, machine: WorkflowMachine, task: TaskSpec, plan: Plan, project_brief: str,
        counters: _RunCounters,
        *,
        user_request: str | None = None,
        final_check: bool = False,
        skills_brief: str = "",
    ) -> tuple[TaskResult, TokenUsage, float]:
        """Run worker on a task with pre-task snapshot, 1-shot diff review, and selective rollback."""
        task_snap = capture_snapshot(self._config.project_root)
        result = self._worker.execute_task(
            task, plan, machine.completed_summaries, project_brief=project_brief,
            skills_brief=skills_brief,
        )
        counters.add(result.turns)
        counters.add_role_cost(self._config.for_role("worker"), result.usage)
        usage, latency = result.usage, result.latency_ms

        while not result.success:
            restore_snapshot(task_snap, self._config.project_root)
            if not machine.can_retry_task(task.id, self._config.task_retry_limit):
                return result, usage, latency
            retry = machine.record_task_retry(task.id)
            self._set_state(
                machine,
                WorkflowState.REWORK,
                f"Rolled back and retrying {task.id} (retry {retry}/{self._config.task_retry_limit})...",
            )
            retry_res = self._worker.execute_task(
                task,
                plan,
                machine.completed_summaries,
                feedback=(
                    "Your previous attempt exhausted its tool-turn budget or aborted and was "
                    "rolled back cleanly. Be concise, avoid repetitive exploration, and finish "
                    "the essential edits and checks."
                ),
                project_brief=project_brief,
                skills_brief=skills_brief,
            )
            counters.add(retry_res.turns)
            counters.add_role_cost(self._config.for_role("worker"), retry_res.usage)
            usage, latency = add_usage(usage, retry_res.usage), latency + retry_res.latency_ms
            result.attempts += 1
            result.turns += retry_res.turns
            result.tool_calls_made += retry_res.tool_calls_made
            result.summary = retry_res.summary
            result.success = retry_res.success
            result.usage, result.latency_ms = usage, round(latency, 2)
            result.recent_actions = retry_res.recent_actions
            result.peak_context_load_pct = max(
                result.peak_context_load_pct, retry_res.peak_context_load_pct
            )
            result.compaction_count += retry_res.compaction_count
            result.tokens_saved_by_compaction += retry_res.tokens_saved_by_compaction

        if self._reviewer is None:
            return result, usage, latency

        while True:
            self._set_state(machine, WorkflowState.TASK_REVIEW, f"Reviewing {task.id}...")
            task_diff = compute_diff(
                task_snap,
                self._config.project_root,
                max_chars=min(self._config.max_output_chars, DIFF_REVIEW_MAX_CHARS),
            )
            task_verify = run_auto_verify(
                self._config.project_root,
                task_diff.changed_files,
                timeout_seconds=self._config.command_timeout_seconds,
            )
            verdict, u_rev, l_rev, rev_calls = self._reviewer.review_task(
                task,
                plan,
                result.summary,
                user_request=user_request,
                final_check=final_check,
                completed_task_ids=set(machine.completed_summaries),
                diff_summary=task_diff,
                verify_output=task_verify,
            )
            counters.add(rev_calls)
            counters.add_role_cost(self._config.for_role("reviewer"), u_rev)
            usage, latency = add_usage(usage, u_rev), latency + l_rev
            result.review_verdict = verdict
            if self._observer:
                self._observer.on_review_verdict(task.id, verdict)
            if verdict.approved:
                return result, usage, latency

            if not machine.can_retry_task(task.id, self._config.task_retry_limit):
                restore_snapshot(task_snap, self._config.project_root)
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
                skills_brief=skills_brief,
            )
            counters.add(rework.turns)
            counters.add_role_cost(self._config.for_role("worker"), rework.usage)
            usage, latency = add_usage(usage, rework.usage), latency + rework.latency_ms
            result.attempts += 1
            result.turns += rework.turns
            result.tool_calls_made += rework.tool_calls_made
            result.summary = rework.summary
            result.usage, result.latency_ms = usage, round(latency, 2)
            result.recent_actions = rework.recent_actions
            result.peak_context_load_pct = max(
                result.peak_context_load_pct, rework.peak_context_load_pct
            )
            result.compaction_count += rework.compaction_count
            result.tokens_saved_by_compaction += rework.tokens_saved_by_compaction
            result.estimated_cost_usd = estimate_cost_usd(
                self._config.model, usage.input_tokens, usage.output_tokens
            )
            if not rework.success:
                restore_snapshot(task_snap, self._config.project_root)
                result.success = False
                return result, usage, latency

    def _completed_result(
        self, machine: WorkflowMachine, plan: Plan, results: list[TaskResult],
        final_review: ReviewVerdict | None, usage: TokenUsage, latency: float,
        counters: _RunCounters,
    ) -> WorkflowResult:
        task_map = {t.id: t.description for t in plan.tasks}
        lines: list[str] = []
        for tr in results:
            desc = (
                tr.summary.strip()
                or (tr.review_verdict.summary.strip() if tr.review_verdict else "")
                or task_map.get(tr.task_id, "Completed.")
            )
            lines.append(f"- **{tr.task_id}**: {desc}")
        summary = "\n".join(lines)
        return WorkflowResult(
            state=machine.state, objective=plan.objective, plan=plan,
            task_results=results, final_review=final_review, summary=summary,
            total_turns=counters.turns, total_llm_calls=counters.llm_calls,
            usage=usage, total_latency_ms=round(latency, 2),
        )

    def _finish_early(
        self, machine: WorkflowMachine, action: str, reply: str,
        usage: TokenUsage, latency: float, *, plan: Plan | None = None,
        counters: _RunCounters | None = None,
    ) -> WorkflowResult:
        state = WorkflowState.CANCELLED if action == "cancel" else WorkflowState.COMPLETED
        summary = reply or ("No further action needed." if action == "cancel" else "Done.")
        self._set_state(machine, state, summary)
        c = counters or _RunCounters()
        result = WorkflowResult(
            state=machine.state, objective=plan.objective if plan else "",
            plan=plan, summary=summary,
            total_turns=c.turns, total_llm_calls=c.llm_calls, usage=usage,
            estimated_cost_usd=c.cost_usd,
            total_latency_ms=round(latency, 2),
        )
        if self._transcript:
            self._transcript.log_assistant_message(summary, metadata={"state": result.state})
        return result

    def _persist_outcome(self, user_request: str, result: WorkflowResult) -> None:
        if self._store is None:
            return
        self._store.record_workflow_run(user_request, result)
        recent_actions: list[str] = []
        for tr in result.task_results:
            recent_actions.extend(tr.recent_actions)
        self._store.update_from_workflow(
            user_request, result, recent_actions=recent_actions[-15:] or None
        )

    def _set_state(self, machine: WorkflowMachine, state: WorkflowState, detail: str) -> None:
        machine.transition(state)
        if self._observer:
            self._observer.on_state_change(state, detail)
