"""Tests for runtime metrics aggregation over .agent/history.jsonl."""

from pathlib import Path

from agent.core.schemas import ReviewVerdict, TaskResult, WorkflowResult
from agent.core.state import WorkflowState
from agent.evals.metrics import aggregate_history
from agent.llm.base import TokenUsage
from agent.persistence.store import ProjectStore


def test_aggregate_history_empty_when_missing(tmp_path: Path) -> None:
    summary = aggregate_history(tmp_path / ".agent" / "history.jsonl")
    assert summary.workflow_runs == 0
    assert summary.task_completion_rate == 0.0


def test_aggregate_history_computes_rates_retries_and_cost(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path)
    run1 = WorkflowResult(
        state=WorkflowState.COMPLETED,
        objective="Build feature",
        task_results=[
            TaskResult(
                task_id="T1",
                success=True,
                summary="Done",
                attempts=2,
                review_verdict=ReviewVerdict(approved=True),
            )
        ],
        final_review=ReviewVerdict(approved=True),
        usage=TokenUsage(input_tokens=100, output_tokens=50, total_tokens=150),
        estimated_cost_usd=0.002,
        total_latency_ms=500.0,
    )
    run2 = WorkflowResult(
        state=WorkflowState.FAILED,
        objective="Fix bug",
        task_results=[
            TaskResult(
                task_id="T1",
                success=False,
                summary="Failed",
                attempts=1,
                review_verdict=ReviewVerdict(approved=False),
            )
        ],
        usage=TokenUsage(input_tokens=60, output_tokens=40, total_tokens=100),
        estimated_cost_usd=0.001,
        total_latency_ms=300.0,
    )
    store.record_workflow_run("req 1", run1)
    store.record_workflow_run("req 2", run2)

    summary = aggregate_history(tmp_path / ".agent" / "history.jsonl")
    assert summary.workflow_runs == 2
    assert summary.completed_runs == 1
    assert summary.total_tasks == 2
    assert summary.completed_tasks == 1
    assert summary.task_completion_rate == 0.5
    assert summary.total_retries == 1
    assert summary.review_rejections == 2
    assert summary.total_tokens == 250
    assert summary.estimated_cost_usd == 0.003
    assert summary.total_latency_ms == 800.0


def test_aggregate_history_tracks_compactions_and_peak_context_load(tmp_path: Path) -> None:
    from agent.llm.base import LLMResponse
    from agent.persistence.telemetry import TelemetryLogger

    telemetry = TelemetryLogger(tmp_path)
    telemetry.log_llm_call(
        LLMResponse(model="m", usage=TokenUsage(input_tokens=12_000, output_tokens=200, total_tokens=12_200)),
        metadata={"context_load_pct": 75.5},
    )
    telemetry.log_compaction(
        stage=2,
        before_tokens=12_000,
        after_tokens=4_000,
        saved_tokens=8_000,
        context_window=16_000,
        role="worker",
    )

    summary = aggregate_history(tmp_path / ".agent" / "history.jsonl")
    assert summary.compactions == 1
    assert summary.tokens_saved_by_compaction == 8_000
    assert summary.peak_context_load_pct == 75.5
