"""Persistent project metadata, working context, and workflow history store."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agent.core.schemas import WorkflowResult
from agent.core.state import WorkflowState
from agent.persistence.telemetry import ensure_agent_dir

MAX_RECENT_CHANGES = 10
MAX_HISTORY_BRIEF_RUNS = 3


class ProjectMetadata(BaseModel):
    """Persistent project metadata stored in .agent/project.json."""

    name: str
    description: str = ""
    tech_stack: list[str] = Field(default_factory=list)
    status: str = "in_progress"


class ProjectContext(BaseModel):
    """Current working context stored in .agent/context.json."""

    objective: str = ""
    architecture: str = ""
    completed_features: list[str] = Field(default_factory=list)
    outstanding_issues: list[str] = Field(default_factory=list)
    recent_changes: list[str] = Field(default_factory=list)


class ProjectStore:
    """Manages .agent/project.json, .agent/context.json, and workflow runs in history.jsonl."""

    def __init__(self, project_root: Path) -> None:
        self._root = project_root.resolve()
        self._agent_dir = self._root / ".agent"
        self._project_path = self._agent_dir / "project.json"
        self._context_path = self._agent_dir / "context.json"
        self._history_path = self._agent_dir / "history.jsonl"

    def load_project(self) -> ProjectMetadata | None:
        if not self._project_path.exists():
            return None
        return ProjectMetadata.model_validate_json(self._project_path.read_text(encoding="utf-8"))

    def save_project(self, metadata: ProjectMetadata) -> None:
        ensure_agent_dir(self._root)
        self._project_path.write_text(metadata.model_dump_json(indent=2) + "\n", encoding="utf-8")

    def load_context(self) -> ProjectContext | None:
        if not self._context_path.exists():
            return None
        return ProjectContext.model_validate_json(self._context_path.read_text(encoding="utf-8"))

    def save_context(self, context: ProjectContext) -> None:
        ensure_agent_dir(self._root)
        self._context_path.write_text(context.model_dump_json(indent=2) + "\n", encoding="utf-8")

    def reset_context(self) -> None:
        """Clear active working context while preserving append-only history.jsonl."""
        if self._context_path.exists():
            self._context_path.unlink()

    def record_workflow_run(self, user_request: str, result: WorkflowResult) -> None:
        """Append a structured workflow_run record to .agent/history.jsonl."""
        ensure_agent_dir(self._root)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": "workflow_run",
            "user_request": user_request,
            "state": result.state,
            "objective": result.objective,
            "plan": result.plan.model_dump() if result.plan else None,
            "task_results": [tr.model_dump() for tr in result.task_results],
            "final_review": result.final_review.model_dump() if result.final_review else None,
            "usage": result.usage.model_dump(),
            "estimated_cost_usd": result.estimated_cost_usd,
            "total_latency_ms": result.total_latency_ms,
        }
        with self._history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    def load_recent_runs(self, limit: int = MAX_HISTORY_BRIEF_RUNS) -> list[dict[str, Any]]:
        """Read the most recent workflow_run entries from history.jsonl."""
        if not self._history_path.exists():
            return []
        runs: list[dict[str, Any]] = []
        for line in self._history_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("event_type") == "workflow_run":
                runs.append(row)
        return runs[-limit:]

    def update_from_workflow(
        self, user_request: str, result: WorkflowResult
    ) -> tuple[ProjectMetadata, ProjectContext]:
        """Update project.json and context.json from a completed or failed workflow."""
        project = self.load_project() or ProjectMetadata(name=self._root.name)
        context = self.load_context() or ProjectContext()

        if result.objective:
            if not project.description:
                project.description = result.objective
            context.objective = result.objective
        project.status = (
            "completed" if result.state == WorkflowState.COMPLETED else "in_progress"
        )

        approved_ids = {tr.task_id for tr in result.task_results if tr.success}
        if result.plan:
            for task in result.plan.tasks:
                if task.id in approved_ids:
                    _append_unique(context.completed_features, task.description)

        for tr in result.task_results:
            if tr.success and tr.summary:
                first_line = tr.summary.splitlines()[0].strip()[:140]
                _append_unique(context.recent_changes, f"{tr.task_id}: {first_line}")
        context.recent_changes = context.recent_changes[-MAX_RECENT_CHANGES:]

        context.outstanding_issues = _extract_outstanding_issues(result)
        self.save_project(project)
        self.save_context(context)
        return project, context

    def format_context_brief(self) -> str:
        """Render saved project metadata, context, and recent runs for prompts."""
        project = self.load_project()
        context = self.load_context()
        runs = self.load_recent_runs()
        if not project and not context and not runs:
            return ""

        sections: list[str] = []
        if project:
            stack = ", ".join(project.tech_stack) if project.tech_stack else "unspecified"
            sections.append(
                f"Project: {project.name} ({project.status})\n"
                f"Description: {project.description or '(none)'}\n"
                f"Tech stack: {stack}"
            )
        if context:
            lines = [f"Current objective: {context.objective or '(none)'}"]
            if context.completed_features:
                lines.append("Completed features: " + "; ".join(context.completed_features[-10:]))
            if context.outstanding_issues:
                lines.append("Outstanding issues: " + "; ".join(context.outstanding_issues))
            if context.recent_changes:
                lines.append("Recent changes: " + "; ".join(context.recent_changes[-5:]))
            sections.append("\n".join(lines))
        if runs:
            run_lines = [
                f"- [{r.get('state')}] {r.get('user_request', '')[:100]}"
                for r in runs
            ]
            sections.append("Recent workflow runs:\n" + "\n".join(run_lines))
        return "\n\n".join(sections)


def _append_unique(items: list[str], value: str) -> None:
    if value and value not in items:
        items.append(value)


def _extract_outstanding_issues(result: WorkflowResult) -> list[str]:
    if result.state == WorkflowState.COMPLETED:
        return []
    issues: list[str] = []
    if result.final_review and not result.final_review.approved:
        issues.extend(i.description for i in result.final_review.issues)
    for tr in result.task_results:
        if not tr.success:
            issues.append(f"{tr.task_id}: {tr.summary.splitlines()[0][:140]}")
    return issues
