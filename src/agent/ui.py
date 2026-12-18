"""Rich terminal rendering and live progress observer for the interactive CLI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.status import Status

from agent.core.loop import LoopResult


def _format_tool_args(args: dict[str, Any]) -> str:
    """Format tool arguments compactly without dumping huge file contents."""
    parts: list[str] = []
    for key, value in args.items():
        if isinstance(value, str) and len(value) > 60:
            parts.append(f"{key}=<{len(value)} chars>")
        else:
            parts.append(f"{key}={value!r}")
    return ", ".join(parts)


class TerminalUI:
    """All terminal input/output formatting and live progress callbacks."""

    def __init__(self, console: Console | None = None) -> None:
        self._console = console or Console()
        self._status: Status | None = None
        self._in_thought = False

    def show_welcome(self, *, model: str, project_root: Path, is_new: bool) -> None:
        """Render the startup banner with active model and project path."""
        mode = "new session" if is_new else "interactive session"
        body = (
            f"[bold]Model:[/bold] {model}\n"
            f"[bold]Project:[/bold] {project_root}\n"
            f"[dim]Type a request, /clear to reset context, or /exit to quit ({mode}).[/dim]"
        )
        self._console.print(
            Panel(body, title="Mini Agentic Coding Assistant", border_style="cyan")
        )

    def prompt_user(self) -> str | None:
        """Read the next user prompt, returning None on EOF or Ctrl-C."""
        try:
            return Prompt.ask("\n[bold cyan]you[/bold cyan]", console=self._console)
        except (EOFError, KeyboardInterrupt):
            self._console.print()
            return None

    def on_step_start(self, step: int, max_steps: int) -> None:
        """Show a spinner while waiting for the model's next turn."""
        self._in_thought = False
        label = "Thinking..." if step == 1 else f"Thinking (step {step}/{max_steps})..."
        self._status = self._console.status(f"[dim]{label}[/dim]", spinner="dots")
        self._status.start()

    def on_thought(self, chunk: str) -> None:
        """Stream model thoughts live in dim italic text."""
        self._stop_status()
        if not self._in_thought:
            self._in_thought = True
            self._console.print("\n[dim italic]thinking:[/dim italic]")
        self._console.print(chunk, style="dim italic", end="", highlight=False)

    def on_text(self, chunk: str) -> None:
        """Transition out of thinking once answer text starts arriving."""
        if self._in_thought:
            self._console.print()
            self._in_thought = False
        if self._status is not None:
            self._status.update("[dim]Drafting response...[/dim]")

    def on_step_end(self) -> None:
        """Clean up active spinner or trailing thought line."""
        self._stop_status()
        if self._in_thought:
            self._console.print()
            self._in_thought = False

    def on_tool_start(self, name: str, args: dict[str, Any]) -> None:
        """Display each tool invocation as it runs."""
        formatted = _format_tool_args(args)
        self._console.print(f"[yellow]▸[/yellow] [bold]{name}[/bold]([dim]{formatted}[/dim])")

    def on_tool_end(self, name: str, output: str, is_error: bool) -> None:
        """Display a concise single-line summary of the tool result."""
        first_line = (output.splitlines()[0] if output else "(no output)").strip()
        if len(first_line) > 120:
            first_line = first_line[:117] + "..."
        if is_error:
            self._console.print(f"  [bold red]✗[/bold red] [red]{first_line}[/red]")
        else:
            self._console.print(f"  [green]✓[/green] [dim]{first_line}[/dim]")

    def show_result(self, result: LoopResult) -> None:
        """Render the final Markdown answer and compact session telemetry."""
        self._console.print()
        border = "yellow" if result.exhausted else "green"
        self._console.print(
            Panel(
                Markdown(result.final_text or "_(empty response)_"),
                title=f"agent · {result.model}",
                border_style=border,
            )
        )
        usage = result.usage
        self._console.print(
            f"[dim]tools: {result.tool_calls_made} · turns: {result.turns} · "
            f"tokens: in={usage.input_tokens} out={usage.output_tokens} "
            f"total={usage.total_tokens} · {result.total_latency_ms:.0f}ms[/dim]"
        )

    def show_info(self, message: str) -> None:
        """Display an informational status message."""
        self._console.print(f"[dim]{message}[/dim]")

    def show_error(self, message: str) -> None:
        """Display an error message."""
        self._stop_status()
        self._console.print(f"[bold red]Error:[/bold red] {message}")

    def _stop_status(self) -> None:
        if self._status is not None:
            self._status.stop()
            self._status = None
