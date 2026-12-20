"""Explicit Python-owned workflow state machine, dependency tracker, and retry limits."""

from __future__ import annotations

from enum import StrEnum

from agent.core.schemas import Plan, TaskSpec


class WorkflowState(StrEnum):
    """Lifecycle states for an orchestrated coding request."""

    IDLE = "IDLE"
    UNDERSTANDING = "UNDERSTANDING"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    PLANNING = "PLANNING"
    EXECUTING = "EXECUTING"
    TASK_REVIEW = "TASK_REVIEW"
    REWORK = "REWORK"
    NEXT_TASK = "NEXT_TASK"
    FINAL_REVIEW = "FINAL_REVIEW"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class TaskStatus(StrEnum):
    """Execution status of an individual planned task."""

    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


ALLOWED_TRANSITIONS: dict[WorkflowState, set[WorkflowState]] = {
    WorkflowState.IDLE: {WorkflowState.UNDERSTANDING},
    WorkflowState.UNDERSTANDING: {
        WorkflowState.PLANNING,
        WorkflowState.NEEDS_CLARIFICATION,
        WorkflowState.COMPLETED,
        WorkflowState.FAILED,
        WorkflowState.CANCELLED,
    },
    WorkflowState.NEEDS_CLARIFICATION: {
        WorkflowState.UNDERSTANDING,
        WorkflowState.PLANNING,
        WorkflowState.COMPLETED,
        WorkflowState.CANCELLED,
    },
    WorkflowState.PLANNING: {
        WorkflowState.EXECUTING,
        WorkflowState.NEEDS_CLARIFICATION,
        WorkflowState.COMPLETED,
        WorkflowState.FAILED,
        WorkflowState.CANCELLED,
    },
    WorkflowState.EXECUTING: {
        WorkflowState.TASK_REVIEW,
        WorkflowState.REWORK,
        WorkflowState.NEXT_TASK,
        WorkflowState.COMPLETED,
        WorkflowState.FAILED,
        WorkflowState.CANCELLED,
    },
    WorkflowState.TASK_REVIEW: {
        WorkflowState.REWORK,
        WorkflowState.NEXT_TASK,
        WorkflowState.FAILED,
        WorkflowState.CANCELLED,
    },
    WorkflowState.REWORK: {
        WorkflowState.TASK_REVIEW,
        WorkflowState.REWORK,
        WorkflowState.NEXT_TASK,
        WorkflowState.FAILED,
        WorkflowState.CANCELLED,
    },
    WorkflowState.NEXT_TASK: {
        WorkflowState.EXECUTING,
        WorkflowState.FINAL_REVIEW,
        WorkflowState.COMPLETED,
        WorkflowState.FAILED,
    },
    WorkflowState.FINAL_REVIEW: {
        WorkflowState.COMPLETED,
        WorkflowState.PLANNING,
        WorkflowState.FAILED,
        WorkflowState.CANCELLED,
    },
    WorkflowState.COMPLETED: set(),
    WorkflowState.FAILED: set(),
    WorkflowState.CANCELLED: set(),
}


class InvalidTransitionError(ValueError):
    """Raised when code attempts an illegal workflow state transition."""


class InvalidPlanError(ValueError):
    """Raised when a generated plan has duplicate IDs, missing deps, or cycles."""


class WorkflowMachine:
    """Tracks workflow state, task statuses, dependency resolution, and retry counters."""

    def __init__(self) -> None:
        self.state: WorkflowState = WorkflowState.IDLE
        self.plan: Plan | None = None
        self.task_statuses: dict[str, TaskStatus] = {}
        self.completed_summaries: dict[str, str] = {}
        self.task_retries: dict[str, int] = {}
        self.final_review_retries: int = 0

    def transition(self, target: WorkflowState) -> None:
        """Move to target state if allowed by ALLOWED_TRANSITIONS."""
        if target not in ALLOWED_TRANSITIONS[self.state]:
            raise InvalidTransitionError(
                f"Cannot transition workflow from {self.state} to {target}."
            )
        self.state = target

    def load_plan(self, plan: Plan, *, preserve_summaries: bool = False) -> None:
        """Validate task IDs/dependencies/acyclic graph and register tasks."""
        completed_ids = set(self.completed_summaries) if preserve_summaries else set()
        _validate_plan_dependencies(plan, satisfied_ids=completed_ids)
        self.plan = plan
        self.task_statuses = {task.id: TaskStatus.PENDING for task in plan.tasks}
        self.task_retries = {task.id: 0 for task in plan.tasks}
        if not preserve_summaries:
            self.completed_summaries = {}

    def next_ready_task(self) -> TaskSpec | None:
        """Return the next PENDING task whose dependencies are all COMPLETED."""
        if self.plan is None:
            return None
        for task in self.plan.tasks:
            if self.task_statuses.get(task.id) != TaskStatus.PENDING:
                continue
            if all(
                self.task_statuses.get(dep) == TaskStatus.COMPLETED
                or dep in self.completed_summaries
                for dep in task.dependencies
            ):
                return task
        return None

    def mark_in_progress(self, task_id: str) -> None:
        self.task_statuses[task_id] = TaskStatus.IN_PROGRESS

    def mark_completed(self, task_id: str, summary: str) -> None:
        self.task_statuses[task_id] = TaskStatus.COMPLETED
        self.completed_summaries[task_id] = summary

    def mark_failed(self, task_id: str) -> None:
        self.task_statuses[task_id] = TaskStatus.FAILED

    def can_retry_task(self, task_id: str, limit: int) -> bool:
        return self.task_retries.get(task_id, 0) < limit

    def record_task_retry(self, task_id: str) -> int:
        self.task_retries[task_id] = self.task_retries.get(task_id, 0) + 1
        return self.task_retries[task_id]

    def can_retry_final_review(self, limit: int) -> bool:
        return self.final_review_retries < limit

    def record_final_review_retry(self) -> int:
        self.final_review_retries += 1
        return self.final_review_retries

    def all_tasks_completed(self) -> bool:
        return bool(self.task_statuses) and all(
            status == TaskStatus.COMPLETED for status in self.task_statuses.values()
        )


def _validate_plan_dependencies(
    plan: Plan, *, satisfied_ids: set[str] | None = None
) -> None:
    """Ensure unique task IDs, valid dependency references, and no cycles."""
    already_done = satisfied_ids or set()
    by_id: dict[str, TaskSpec] = {}
    for task in plan.tasks:
        if task.id in by_id:
            raise InvalidPlanError(f"Duplicate task ID: '{task.id}'.")
        by_id[task.id] = task

    for task in plan.tasks:
        for dep in task.dependencies:
            if dep not in by_id and dep not in already_done:
                raise InvalidPlanError(
                    f"Task '{task.id}' depends on unknown task '{dep}'."
                )

    _check_acyclic(by_id, already_done)


def _check_acyclic(by_id: dict[str, TaskSpec], already_done: set[str]) -> None:
    """Detect dependency cycles using Kahn's topological sort."""
    in_degree = {
        tid: sum(1 for dep in task.dependencies if dep not in already_done)
        for tid, task in by_id.items()
    }
    dependents: dict[str, list[str]] = {tid: [] for tid in by_id}
    for tid, task in by_id.items():
        for dep in task.dependencies:
            if dep not in already_done:
                dependents[dep].append(tid)

    ready = [tid for tid, deg in in_degree.items() if deg == 0]
    visited = 0
    while ready:
        current = ready.pop(0)
        visited += 1
        for child in dependents[current]:
            in_degree[child] -= 1
            if in_degree[child] == 0:
                ready.append(child)

    if visited != len(by_id):
        raise InvalidPlanError("Plan contains a circular task dependency.")
