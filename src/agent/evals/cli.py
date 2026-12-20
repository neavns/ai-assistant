"""Typer CLI for running evaluations, viewing runtime metrics, and comparing baselines."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agent.config import AgentConfig, ProviderType
from agent.core.schemas import Plan, ReviewVerdict, TaskResult, TaskSpec
from agent.core.state import WorkflowState
from agent.evals.cases.dataset import get_cases
from agent.evals.dashboard import build_dashboard
from agent.evals.metrics import aggregate_history
from agent.evals.runner import (
    BaselineDiff,
    EvalReport,
    compare_reports,
    load_report,
    run_eval_suite,
    save_report,
)
from agent.llm.factory import build_role_clients
from agent.persistence.telemetry import format_cost

app = typer.Typer(
    name="agent-eval",
    help="Run regression evaluations, inspect runtime metrics, and compare baselines.",
    add_completion=False,
)


@app.command("run")
def run_command(
    cases: Annotated[
        list[str] | None,
        typer.Option("--case", "-c", help="Specific eval case ID(s) to run."),
    ] = None,
    provider: Annotated[
        ProviderType | None,
        typer.Option("--provider", help="LLM backend: genai or local."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Override model ID."),
    ] = None,
    base_url: Annotated[
        str | None,
        typer.Option("--base-url", help="Base URL for local HTTP LLM server."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Path to save the JSON evaluation report."),
    ] = None,
    baseline: Annotated[
        Path | None,
        typer.Option("--baseline", "-b", help="Baseline report JSON to compare against."),
    ] = None,
    runs: Annotated[
        int,
        typer.Option("--runs", "-r", min=1, help="Number of times to repeat each eval case."),
    ] = 1,
    temperature: Annotated[
        float | None,
        typer.Option("--temperature", help="Override sampling temperature (e.g. 0.0 for deterministic evals)."),
    ] = None,
) -> None:
    """Run predefined coding evaluation cases and print a scored report."""
    console = Console()
    selected = get_cases(cases)
    config = AgentConfig.from_env(model=model, provider=provider, base_url=base_url)
    if temperature is not None:
        config = config.model_copy(update={"temperature": temperature})
    try:
        role_clients = build_role_clients(config)
    except ValueError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[bold cyan]Running {len(selected)} eval case(s)[/bold cyan] "
        f"[dim](provider={config.provider}, model={config.model})[/dim]"
    )
    report = run_eval_suite(
        selected,
        config=config,
        client=role_clients.orchestrator,
        role_clients=role_clients,
        runs=runs,
        observer=_EvalProgressObserver(console),
        on_case_start=lambda c, i, n: console.print(f"\n[bold][{i}/{n}][/bold] {c.id} — {c.name}"),
        on_case_end=lambda r: _print_case_outcome(console, r),
    )

    _render_report(console, report)
    save_path = output or _default_report_path(config.model)
    save_report(report, save_path)
    console.print(f"[dim]Saved report to {save_path}[/dim]")
    if output is None:
        dash_path, dash_count = build_dashboard(Path(".eval_results"), Path("docs"))
        console.print(f"[dim]Updated dashboard at {dash_path} ({dash_count} report(s))[/dim]")

    if baseline is not None:
        diff = compare_reports(report, load_report(baseline))
        _render_diff(console, diff)


@app.command("metrics")
def metrics_command(
    project: Annotated[
        Path,
        typer.Option("--project", "-p", help="Project directory containing .agent/history.jsonl."),
    ] = Path("."),
) -> None:
    """Aggregate runtime metrics from a project's .agent/history.jsonl."""
    console = Console()
    summary = aggregate_history(project.expanduser().resolve() / ".agent" / "history.jsonl")
    table = Table(title="Runtime Metrics Summary", show_header=True, header_style="bold cyan")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Workflow runs", f"{summary.completed_runs}/{summary.workflow_runs} completed")
    table.add_row(
        "Task completion",
        f"{summary.completed_tasks}/{summary.total_tasks} ({summary.task_completion_rate:.0%})",
    )
    table.add_row(
        "Review rejection rate",
        f"{summary.review_rejections}/{summary.total_reviews} ({summary.review_rejection_rate:.0%})",
    )
    table.add_row("Total retries", str(summary.total_retries))
    table.add_row(
        "Tokens (in / out / total)",
        f"{summary.input_tokens} / {summary.output_tokens} / {summary.total_tokens}",
    )
    table.add_row("Estimated cost", format_cost(summary.estimated_cost_usd))
    table.add_row("Total latency", f"{summary.total_latency_ms:.0f}ms")
    console.print(table)


@app.command("compare")
def compare_command(
    current: Annotated[Path, typer.Argument(help="Current EvalReport JSON path.")],
    baseline: Annotated[Path, typer.Argument(help="Baseline EvalReport JSON path.")],
) -> None:
    """Compare two saved EvalReport JSON files."""
    console = Console()
    diff = compare_reports(load_report(current), load_report(baseline))
    _render_diff(console, diff)


@app.command("dashboard")
def dashboard_command(
    results_dir: Annotated[
        Path,
        typer.Option("--results-dir", help="Directory containing saved eval JSON reports."),
    ] = Path(".eval_results"),
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Output directory for index.html and eval_data.json."),
    ] = Path("docs"),
) -> None:
    """Build the static HTML evaluation dashboard from saved JSON reports."""
    console = Console()
    index_path, count = build_dashboard(results_dir, output_dir)
    console.print(
        f"[bold green]Built eval dashboard[/bold green] at [cyan]{index_path}[/cyan] "
        f"[dim]({count} report(s) from {results_dir})[/dim]"
    )


class _EvalProgressObserver:
    """Compact live progress output for eval runs (also enables streaming & loop guard)."""

    def __init__(self, console: Console) -> None:
        self._console = console

    def on_state_change(self, state: WorkflowState, detail: str = "") -> None:
        if state in {WorkflowState.NEXT_TASK, WorkflowState.EXECUTING}:
            return
        suffix = f" {detail}" if detail else ""
        self._console.print(f"  [dim cyan]◆ {state.value}[/dim cyan][dim]{suffix}[/dim]")

    def on_plan_created(self, plan: Plan) -> None:
        ids = ", ".join(t.id for t in plan.tasks)
        self._console.print(f"  [dim]plan: {len(plan.tasks)} task(s) ({ids})[/dim]")

    def on_task_start(self, task: TaskSpec, index: int, total: int) -> None:
        self._console.print(f"  [blue]▸ [{index}/{total}] {task.id}[/blue] [dim]{task.description}[/dim]")

    def on_task_end(self, task: TaskSpec, result: TaskResult) -> None:
        mark = "[green]✓[/green]" if result.success else "[red]✗[/red]"
        self._console.print(
            f"    {mark} [dim]{task.id} (tools={result.tool_calls_made}, turns={result.turns})[/dim]"
        )

    def on_review_verdict(self, scope: str, verdict: ReviewVerdict) -> None:
        label = "[green]APPROVED[/green]" if verdict.approved else "[red]REJECTED[/red]"
        self._console.print(f"    [dim]review {scope}:[/dim] {label}")

    def on_step_start(self, step: int, max_steps: int) -> None:
        pass

    def on_thought(self, chunk: str) -> None:
        pass

    def on_text(self, chunk: str) -> None:
        pass

    def on_step_end(self) -> None:
        pass

    def on_tool_start(self, name: str, args: dict[str, Any]) -> None:
        arg_preview = next((f"{k}={v!r}" for k, v in args.items() if isinstance(v, str) and len(v) < 50), "")
        self._console.print(f"    [yellow]▸[/yellow] [dim]{name}({arg_preview})[/dim]")

    def on_tool_end(self, name: str, output: str, is_error: bool) -> None:
        if is_error:
            first = (output.splitlines()[0] if output else "error")[:100]
            self._console.print(f"      [red]✗ {first}[/red]")
        elif "— WARNING:" in output:
            first = output.splitlines()[0][:120]
            self._console.print(f"      [yellow]⚠ {first}[/yellow]")


def _print_case_outcome(console: Console, r: object) -> None:
    from agent.evals.runner import CaseEvalResult

    assert isinstance(r, CaseEvalResult)
    badge = "[green]PASS[/green]" if r.test_passed else "[bold red]FAIL[/bold red]"
    console.print(
        f"  {badge} [dim](state={r.workflow_state}, turns={r.total_turns}, "
        f"retries={r.retries}, tokens={r.usage.total_tokens}, "
        f"{format_cost(r.estimated_cost_usd)}, {r.latency_ms:.0f}ms)[/dim]"
    )
    if not r.test_passed and r.verify_output:
        preview = " | ".join(r.verify_output.strip().splitlines()[:3])[:240]
        console.print(f"  [red]{preview}[/red]")


def _render_report(console: Console, report: EvalReport) -> None:
    table = Table(show_header=True, header_style="bold cyan", expand=True)
    table.add_column("Case")
    table.add_column("Result", width=8)
    table.add_column("State", width=12)
    table.add_column("Turns", justify="right", width=7)
    table.add_column("Retries", justify="right", width=8)
    table.add_column("Tokens", justify="right", width=10)
    table.add_column("Latency", justify="right", width=10)
    for c in report.cases:
        status = "[green]PASS[/green]" if c.test_passed else "[bold red]FAIL[/bold red]"
        table.add_row(
            c.case_id, status, c.workflow_state, str(c.total_turns), str(c.retries),
            str(c.usage.total_tokens), f"{c.latency_ms:.0f}ms",
        )
    console.print()
    console.print(
        Panel(
            table,
            title=f"Eval Score: {report.evaluation_score:.0%} · {report.model}",
            border_style="green" if report.evaluation_score >= 0.75 else "yellow",
        )
    )
    ver_parts: list[str] = []
    if report.app_version:
        ver_parts.append(f"v{report.app_version}")
    if report.git_commit:
        ver_parts.append(f"{report.git_commit}{'*' if report.git_dirty else ''}")
    ver_prefix = f"version={' '.join(ver_parts)} · " if ver_parts else ""
    console.print(
        f"[dim]{ver_prefix}prompts: orch={report.orchestrator_prompt_version} "
        f"worker={report.worker_prompt_version} rev={report.reviewer_prompt_version} · "
        f"avg_turns={report.avg_turns_per_case:.1f} ({report.total_llm_calls} calls) · "
        f"tokens={report.total_tokens} · {format_cost(report.estimated_cost_usd)} · "
        f"{report.total_latency_ms:.0f}ms[/dim]"
    )


def _render_diff(console: Console, diff: BaselineDiff) -> None:
    lines = [
        f"Models: {diff.baseline_model} -> {diff.current_model}",
        f"Score delta: {diff.score_delta:+.2%}",
        f"Turns delta: {diff.turns_delta:+d} (LLM calls: {diff.llm_calls_delta:+d})",
        f"Retries delta: {diff.retries_delta:+d}",
        f"Tokens delta: {diff.tokens_delta:+d}",
        f"Latency delta: {diff.latency_ms_delta:+.0f}ms",
        f"Regressions: {', '.join(diff.regressions) if diff.regressions else 'none'}",
        f"Improvements: {', '.join(diff.improvements) if diff.improvements else 'none'}",
    ]
    border = "red" if diff.regressions else "green"
    console.print(Panel("\n".join(lines), title="Baseline Comparison", border_style=border))


def _default_report_path(model: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_model = model.replace("/", "_").replace(":", "_")
    return Path(".eval_results") / f"{stamp}_{safe_model}.json"


if __name__ == "__main__":
    app()
