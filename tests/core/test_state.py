"""Tests for workflow state machine and task dependency resolution."""

import pytest

from agent.core.schemas import Plan, TaskSpec
from agent.core.state import (
    InvalidPlanError,
    InvalidTransitionError,
    WorkflowMachine,
    WorkflowState,
)


def test_state_machine_enforces_valid_transitions() -> None:
    machine = WorkflowMachine()
    assert machine.state == WorkflowState.IDLE

    machine.transition(WorkflowState.UNDERSTANDING)
    machine.transition(WorkflowState.PLANNING)
    machine.transition(WorkflowState.EXECUTING)
    machine.transition(WorkflowState.NEXT_TASK)
    machine.transition(WorkflowState.COMPLETED)

    with pytest.raises(InvalidTransitionError):
        machine.transition(WorkflowState.EXECUTING)


def test_load_plan_and_resolve_dependencies_in_order() -> None:
    plan = Plan(
        objective="Build app",
        tasks=[
            TaskSpec(id="T2", description="Write tests", dependencies=["T1"]),
            TaskSpec(id="T1", description="Create module", dependencies=[]),
            TaskSpec(id="T3", description="Wire CLI", dependencies=["T1", "T2"]),
        ],
    )
    machine = WorkflowMachine()
    machine.load_plan(plan)

    first = machine.next_ready_task()
    assert first is not None and first.id == "T1"
    machine.mark_completed("T1", "Created module")

    second = machine.next_ready_task()
    assert second is not None and second.id == "T2"
    machine.mark_completed("T2", "Wrote tests")

    third = machine.next_ready_task()
    assert third is not None and third.id == "T3"
    machine.mark_completed("T3", "Wired CLI")

    assert machine.next_ready_task() is None
    assert machine.all_tasks_completed() is True


def test_load_plan_rejects_duplicate_ids() -> None:
    plan = Plan(
        objective="Dup",
        tasks=[
            TaskSpec(id="T1", description="A"),
            TaskSpec(id="T1", description="B"),
        ],
    )
    with pytest.raises(InvalidPlanError, match="Duplicate task ID"):
        WorkflowMachine().load_plan(plan)


def test_load_plan_rejects_unknown_dependency() -> None:
    plan = Plan(
        objective="Missing dep",
        tasks=[TaskSpec(id="T1", description="A", dependencies=["T99"])],
    )
    with pytest.raises(InvalidPlanError, match="unknown task"):
        WorkflowMachine().load_plan(plan)


def test_load_plan_rejects_circular_dependencies() -> None:
    plan = Plan(
        objective="Cycle",
        tasks=[
            TaskSpec(id="T1", description="A", dependencies=["T2"]),
            TaskSpec(id="T2", description="B", dependencies=["T1"]),
        ],
    )
    with pytest.raises(InvalidPlanError, match="circular"):
        WorkflowMachine().load_plan(plan)


def test_review_rework_transitions_and_retry_counters() -> None:
    plan = Plan(objective="Review flow", tasks=[TaskSpec(id="T1", description="A")])
    machine = WorkflowMachine()
    machine.transition(WorkflowState.UNDERSTANDING)
    machine.transition(WorkflowState.PLANNING)
    machine.load_plan(plan)

    machine.transition(WorkflowState.EXECUTING)
    machine.transition(WorkflowState.TASK_REVIEW)
    assert machine.can_retry_task("T1", limit=2) is True
    assert machine.record_task_retry("T1") == 1
    machine.transition(WorkflowState.REWORK)
    machine.transition(WorkflowState.TASK_REVIEW)
    machine.transition(WorkflowState.NEXT_TASK)
    machine.transition(WorkflowState.FINAL_REVIEW)
    assert machine.can_retry_final_review(limit=1) is True
    assert machine.record_final_review_retry() == 1
    assert machine.can_retry_final_review(limit=1) is False
    machine.transition(WorkflowState.PLANNING)
