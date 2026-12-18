"""Typer CLI entrypoints and interactive tool-enabled session loop."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from agent.config import AgentConfig
from agent.core.loop import run_tool_loop
from agent.llm.base import LLMClient, Message
from agent.llm.genai import GenAIClient
from agent.persistence.telemetry import TelemetryLogger
from agent.tools.registry import ToolRegistry, build_toolset
from agent.ui import TerminalUI

EXIT_COMMANDS = {"/exit", "/quit", "exit", "quit"}
CLEAR_COMMANDS = {"/clear", "/new"}

SYSTEM_PROMPT = (
    "You are a pragmatic autonomous coding assistant working inside the user's project directory. "
    "Use your tools (`list_files`, `read_file`, `search_files`, `write_file`, `edit_file`, "
    "`execute_command`) to inspect the codebase, directly create or modify files, and run tests. "
    "Do NOT paste code blocks and ask the user to copy-paste them when you can write or edit the "
    "files directly. After making changes, briefly summarize what you created or updated."
)
SYSTEM_PROMPT_VERSION = "1.1"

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
    tools: ToolRegistry | None = None,
    is_new: bool = False,
) -> None:
    """Run a multi-turn interactive session with tool execution."""
    active_tools = tools or build_toolset("worker", config.project_root, config)
    history: list[Message] = []
    ui.show_welcome(model=config.model, project_root=config.project_root, is_new=is_new)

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
            history.clear()
            ui.show_info("Conversation context cleared.")
            continue

        _handle_turn(
            user_text=cleaned,
            history=history,
            config=config,
            client=client,
            tools=active_tools,
            telemetry=telemetry,
            ui=ui,
        )


def _handle_turn(
    *,
    user_text: str,
    history: list[Message],
    config: AgentConfig,
    client: LLMClient,
    tools: ToolRegistry,
    telemetry: TelemetryLogger,
    ui: TerminalUI,
) -> None:
    """Execute one user request through the bounded tool-calling loop."""
    snapshot_len = len(history)
    history.append(Message(role="user", content=user_text))
    try:
        result = run_tool_loop(
            messages=history,
            client=client,
            tools=tools,
            system_instruction=SYSTEM_PROMPT,
            max_turns=config.max_tool_turns,
            telemetry=telemetry,
            prompt_version=SYSTEM_PROMPT_VERSION,
            observer=ui,
        )
    except Exception as exc:
        del history[snapshot_len:]
        ui.show_error(str(exc))
        return

    ui.show_result(result)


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
) -> None:
    """Start the interactive coding assistant."""
    ui = TerminalUI()
    config = AgentConfig.from_env(project_root=project, model=model)
    try:
        client = GenAIClient(config)
    except ValueError as exc:
        ui.show_error(str(exc))
        raise typer.Exit(code=1) from exc

    telemetry = TelemetryLogger(config.project_root)
    run_interactive_session(
        config=config,
        client=client,
        telemetry=telemetry,
        ui=ui,
        is_new=new,
    )


if __name__ == "__main__":
    app()
