"""Typer CLI entrypoints and orchestrated interactive session loop."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from agent.agents.orchestrator import OrchestratorAgent
from agent.agents.reviewer import ReviewerAgent
from agent.agents.worker import WorkerAgent
from agent.config import AgentConfig, ProviderType
from agent.core.state import WorkflowState
from agent.llm.base import LLMClient
from agent.llm.factory import RoleClients, build_client, build_role_clients
from agent.persistence.store import ProjectStore
from agent.persistence.telemetry import TelemetryLogger
from agent.persistence.transcript import TranscriptLogger
from agent.ui import TerminalUI

EXIT_COMMANDS = {"/exit", "/quit", "exit", "quit"}
CLEAR_COMMANDS = {"/clear", "/new"}

app = typer.Typer(
    name="agent",
    help="Minimal autonomous multi-agent coding assistant.",
    add_completion=False,
)


def run_interactive_session(
    *,
    config: AgentConfig,
    client: LLMClient,
    telemetry: TelemetryLogger,
    ui: TerminalUI,
    store: ProjectStore | None = None,
    orchestrator: OrchestratorAgent | None = None,
    role_clients: RoleClients | None = None,
    is_new: bool = False,
) -> None:
    """Run an interactive session delegating each request to the Orchestrator."""
    active_store = store or ProjectStore(config.project_root)
    if is_new:
        active_store.reset_context()
    existing_context = active_store.load_context()
    session_id = active_store.get_or_create_session_id(force_new=is_new)
    transcript = TranscriptLogger(config.project_root, session_id=session_id)
    active_orchestrator = orchestrator or _build_orchestrator(
        config=config,
        client=client,
        role_clients=role_clients,
        store=active_store,
        telemetry=telemetry,
        transcript=transcript,
        ui=ui,
    )
    prior_summaries: list[str] = []
    ui.show_welcome(
        model=config.model,
        project_root=config.project_root,
        is_new=is_new,
        context_window=config.effective_context_window,
    )
    if existing_context and existing_context.unfinished_run:
        run = existing_context.unfinished_run
        total_tasks = len(run.plan.tasks) if run.plan else 0
        failed_note = f", failed: {run.failed_task_id}" if run.failed_task_id else ""
        ui.show_info(
            f"Unfinished work: {run.objective or run.user_request} "
            f"({len(run.completed_task_ids)}/{total_tasks} tasks done{failed_note}) — "
            "type 'continue' to resume or /new to start fresh"
        )
    elif existing_context and existing_context.objective:
        ui.show_info(
            f"Loaded project context: {existing_context.objective} "
            f"({len(existing_context.completed_features)} completed task(s))"
        )

    while True:
        user_input = ui.prompt_user()
        if user_input is None:
            ui.show_info("Session ended.")
            return

        cleaned = user_input.strip()
        if not cleaned:
            continue
        if cleaned.lower() in EXIT_COMMANDS:
            ui.show_info("Goodbye.")
            return
        if cleaned.lower() in CLEAR_COMMANDS:
            prior_summaries.clear()
            active_store.reset_context()
            new_sid = active_store.get_or_create_session_id(force_new=True)
            transcript.set_session_id(new_sid)
            ui.show_info("Session and project context cleared.")
            continue

        _handle_request(
            user_request=cleaned,
            prior_summaries=prior_summaries,
            orchestrator=active_orchestrator,
            ui=ui,
        )


def _build_orchestrator(
    *,
    config: AgentConfig,
    client: LLMClient,
    store: ProjectStore,
    telemetry: TelemetryLogger,
    transcript: TranscriptLogger,
    ui: TerminalUI,
    role_clients: RoleClients | None = None,
) -> OrchestratorAgent:
    """Assemble Orchestrator, Worker, and Reviewer with role-scoped toolsets and clients."""
    orch_client = role_clients.orchestrator if role_clients else client
    worker_client = role_clients.worker if role_clients else client
    reviewer_client = role_clients.reviewer if role_clients else client
    compaction_client = role_clients.compaction if role_clients else None
    worker = WorkerAgent(
        config=config.for_role("worker"),
        client=worker_client,
        compaction_client=compaction_client,
        telemetry=telemetry,
        transcript=transcript,
        observer=ui,
    )
    reviewer = ReviewerAgent(
        config=config.for_role("reviewer"),
        client=reviewer_client,
        telemetry=telemetry,
        transcript=transcript,
        observer=ui,
    )
    return OrchestratorAgent(
        config=config,
        client=orch_client,
        worker=worker,
        reviewer=reviewer,
        store=store,
        telemetry=telemetry,
        transcript=transcript,
        observer=ui,
    )


def _handle_request(
    *,
    user_request: str,
    prior_summaries: list[str],
    orchestrator: OrchestratorAgent,
    ui: TerminalUI,
) -> None:
    """Run one user request through the Orchestrator and display the outcome."""
    try:
        result = orchestrator.run(
            user_request,
            prior_summaries=prior_summaries,
            clarification_provider=ui.prompt_clarification,
        )
    except Exception as exc:
        ui.show_error(str(exc))
        return

    if result.state == WorkflowState.COMPLETED and result.objective:
        prior_summaries.append(result.objective)
    elif result.state == WorkflowState.FAILED:
        label = result.objective or user_request[:80]
        reason = (result.summary.splitlines()[0].strip()[:140]) if result.summary else "failed"
        prior_summaries.append(f"[FAILED] {label}: {reason}")
    ui.show_workflow_result(result)


def _build_client(config: AgentConfig) -> LLMClient:
    """Instantiate the configured LLM backend (Google GenAI or local HTTP server)."""
    return build_client(config)


@app.command()
def main(
    project: Annotated[
        Path | None,
        typer.Option("--project", "-p", help="Target project directory."),
    ] = None,
    new: Annotated[
        bool,
        typer.Option("--new", help="Start a fresh session."),
    ] = False,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Override the configured model ID."),
    ] = None,
    provider: Annotated[
        ProviderType | None,
        typer.Option("--provider", help="LLM backend: genai or local."),
    ] = None,
    base_url: Annotated[
        str | None,
        typer.Option("--base-url", help="Base URL for a local HTTP LLM server."),
    ] = None,
) -> None:
    """Start the interactive coding assistant."""
    ui = TerminalUI()
    config = AgentConfig.from_env(
        project_root=project, model=model, provider=provider, base_url=base_url
    )
    try:
        role_clients = build_role_clients(config)
    except ValueError as exc:
        ui.show_error(str(exc))
        raise typer.Exit(code=1) from exc

    telemetry = TelemetryLogger(config.project_root)
    run_interactive_session(
        config=config,
        client=role_clients.orchestrator,
        role_clients=role_clients,
        telemetry=telemetry,
        ui=ui,
        is_new=new,
    )


if __name__ == "__main__":
    app()
