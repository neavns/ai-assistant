"""Rich terminal rendering and live progress observer for the interactive CLI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.rule import Rule
from rich.status import Status
from rich.table import Table

from agent.core.schemas import Plan, ReviewVerdict, TaskResult, TaskSpec, WorkflowResult
from agent.core.state import WorkflowState
from agent.llm.base import TokenUsage
from agent.persistence.telemetry import estimate_cost_usd, format_cost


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

    def prompt_clarification(self, question: str) -> str | None:
        """Ask the user a clarification question and return their answer."""
        self._stop_status()
        self._console.print(
            Panel(question, title="Clarification Needed", border_style="yellow")
        )
        try:
            return Prompt.ask("[bold yellow]answer[/bold yellow]", console=self._console)
        except (EOFError, KeyboardInterrupt):
            self._console.print()
            return None

    def on_state_change(self, state: WorkflowState, detail: str = "") -> None:
        """Render a compact workflow state transition line."""
        self._stop_status()
        if state in {WorkflowState.NEXT_TASK, WorkflowState.EXECUTING}:
            return
        suffix = f" [dim]{detail}[/dim]" if detail else ""
        self._console.print(f"\n[bold cyan]◆ {state.value}[/bold cyan]{suffix}")

    def on_plan_created(self, plan: Plan) -> None:
        """Render the generated execution plan as a Rich table."""
        table = Table(show_header=True, header_style="bold cyan", expand=True)
        table.add_column("ID", style="bold", width=6)
        table.add_column("Task")
        table.add_column("Depends On", style="dim", width=14)
        for task in plan.tasks:
            deps = ", ".join(task.dependencies) if task.dependencies else "—"
            table.add_row(task.id, task.description, deps)
        self._console.print()
        self._console.print(
            Panel(table, title=f"Plan · {plan.objective}", border_style="cyan")
        )
        if plan.acceptance_criteria:
            criteria = "\n".join(f"  • {item}" for item in plan.acceptance_criteria)
            self._console.print(f"[dim]Acceptance criteria:\n{criteria}[/dim]")

    def on_task_start(self, task: TaskSpec, index: int, total: int) -> None:
        """Print a clear visual divider when a worker begins a task."""
        self._console.print()
        self._console.print(
            Rule(f"[bold]Task {index}/{total} · {task.id}[/bold] — {task.description}", style="blue")
        )

    def on_task_end(self, task: TaskSpec, result: TaskResult) -> None:
        """Print concise worker task completion status."""
        icon = "[green]✓[/green]" if result.success else "[bold red]✗[/bold red]"
        attempts = f", attempts={result.attempts}" if result.attempts > 1 else ""
        u = result.usage
        cost = format_cost(result.estimated_cost_usd)
        self._console.print(
            f"{icon} [bold]{task.id}[/bold] "
            f"[dim](tools={result.tool_calls_made}, turns={result.turns}"
            f"{attempts}, in={u.input_tokens} out={u.output_tokens} {cost})[/dim]"
        )

    def on_review_verdict(self, scope: str, verdict: ReviewVerdict) -> None:
        """Display structured task-level or final reviewer feedback."""
        self._stop_status()
        status_label = "APPROVED" if verdict.approved else "REJECTED"
        border = "green" if verdict.approved else "red"
        lines: list[str] = []
        if verdict.summary:
            lines.append(verdict.summary)
        for issue in verdict.issues:
            lines.append(f"• [{issue.severity}] {issue.description}")
        if verdict.suggested_actions:
            lines.append("[bold]Suggested actions:[/bold]")
            lines.extend(f"  - {action}" for action in verdict.suggested_actions)
        body = "\n".join(lines) or status_label
        self._console.print(
            Panel(body, title=f"Review · {scope} — {status_label}", border_style=border)
        )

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

    def on_turn_metrics(self, model: str, usage: TokenUsage, latency_ms: float) -> None:
        """Print compact per-turn token counts and estimated cost."""
        cost = format_cost(estimate_cost_usd(model, usage.input_tokens, usage.output_tokens))
        self._console.print(
            f"  [dim]tokens: in={usage.input_tokens} out={usage.output_tokens} "
            f"· {cost} · {latency_ms:.0f}ms[/dim]"
        )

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

    def show_workflow_result(self, result: WorkflowResult) -> None:
        """Render the final orchestrated summary panel and aggregate metrics."""
        self._console.print()
        border = "green" if result.state == WorkflowState.COMPLETED else "yellow"
        title = f"workflow · {result.state}"
        self._console.print(
            Panel(Markdown(result.summary or "_(done)_"), title=title, border_style=border)
        )
        usage = result.usage
        cost = format_cost(result.estimated_cost_usd)
        self._console.print(
            f"[dim]tasks: {len(result.task_results)} · "
            f"tokens: in={usage.input_tokens} out={usage.output_tokens} "
            f"total={usage.total_tokens} · {cost} · {result.total_latency_ms:.0f}ms[/dim]"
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
