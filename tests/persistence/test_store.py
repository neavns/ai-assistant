"""Tests for ProjectStore (.agent/project.json, context.json, history.jsonl)."""

from pathlib import Path

from agent.core.schemas import (
    Plan,
    ReviewIssue,
    ReviewVerdict,
    TaskResult,
    TaskSpec,
    WorkflowResult,
)
from agent.core.state import WorkflowState
from agent.persistence.store import ProjectMetadata, ProjectStore


def test_store_updates_project_context_and_history_on_completion(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path)
    plan = Plan(
        objective="Build todo app",
        tasks=[
            TaskSpec(id="T1", description="Create todo model"),
            TaskSpec(id="T2", description="Add persistence", dependencies=["T1"]),
        ],
    )
    result = WorkflowResult(
        state=WorkflowState.COMPLETED,
        objective="Build todo app",
        plan=plan,
        task_results=[
            TaskResult(task_id="T1", success=True, summary="Created todo.py"),
            TaskResult(task_id="T2", success=True, summary="Added JSON storage"),
        ],
        final_review=ReviewVerdict(approved=True, summary="All checks pass"),
    )

    store.record_workflow_run("Build a todo app", result)
    project, context = store.update_from_workflow("Build a todo app", result)

    assert project.name == tmp_path.name
    assert project.status == "completed"
    assert context.objective == "Build todo app"
    assert context.completed_features == ["Create todo model", "Add persistence"]
    assert context.outstanding_issues == []
    assert len(store.load_recent_runs()) == 1

    brief = store.format_context_brief()
    assert "Build todo app" in brief
    assert "Create todo model" in brief
    assert "Build a todo app" in brief


def test_store_records_outstanding_issues_on_failure_and_resets_context(
    tmp_path: Path,
) -> None:
    store = ProjectStore(tmp_path)
    store.save_project(ProjectMetadata(name="demo", tech_stack=["Python"]))
    failed = WorkflowResult(
        state=WorkflowState.FAILED,
        objective="Fix auth",
        task_results=[TaskResult(task_id="T1", success=False, summary="Tests failed")],
        final_review=ReviewVerdict(
            approved=False,
            issues=[ReviewIssue(severity="high", description="Login broken")],
        ),
    )

    _, context = store.update_from_workflow("Fix auth", failed)
    assert "Login broken" in context.outstanding_issues
    assert any("Tests failed" in item for item in context.outstanding_issues)

    store.reset_context()
    assert store.load_context() is None
    assert store.load_project() is not None


def test_store_saves_unfinished_run_on_failure_and_clears_on_completion(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path)
    plan = Plan(
        objective="Build CLI notes app",
        acceptance_criteria=["Add notes", "List notes", "Delete notes"],
        tasks=[
            TaskSpec(id="T1", description="Create note storage"),
            TaskSpec(id="T2", description="Add list command", dependencies=["T1"]),
            TaskSpec(id="T3", description="Add delete command", dependencies=["T2"]),
        ],
    )
    failed = WorkflowResult(
        state=WorkflowState.FAILED,
        objective="Build CLI notes app",
        plan=plan,
        task_results=[
            TaskResult(task_id="T1", success=True, summary="Created storage.py"),
            TaskResult(task_id="T2", success=False, summary="Rejected: missing empty-state handling"),
        ],
        summary="Stopped: task T2 failed. Rejected: missing empty-state handling",
    )

    _, ctx = store.update_from_workflow(
        "Build a notes CLI", failed, recent_actions=["turn 1: write_file(notes.py) -> ok"]
    )
    assert ctx.unfinished_run is not None
    assert ctx.unfinished_run.completed_task_ids == ["T1"]
    assert ctx.unfinished_run.failed_task_id == "T2"
    assert ctx.unfinished_run.pending_task_ids == ["T3"]
    assert "missing empty-state handling" in ctx.unfinished_run.failure_reason

    brief = store.format_context_brief()
    assert "Unfinished previous workflow" in brief
    assert "T1 (Created storage.py)" in brief
    assert "T2 (Add list command)" in brief
    assert "T3 (Add delete command)" in brief
    assert "turn 1: write_file(notes.py) -> ok" in brief

    sid1 = store.get_or_create_session_id()
    assert store.get_or_create_session_id() == sid1
    sid2 = store.get_or_create_session_id(force_new=True)
    assert sid2 != sid1

    completed = WorkflowResult(
        state=WorkflowState.COMPLETED,
        objective="Build CLI notes app",
        plan=plan,
        task_results=[TaskResult(task_id="T2", success=True, summary="Fixed list command")],
    )
    _, ctx_done = store.update_from_workflow("continue", completed)
    assert ctx_done.unfinished_run is None
    assert "Unfinished previous workflow" not in store.format_context_brief()
