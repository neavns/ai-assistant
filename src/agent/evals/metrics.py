"""Runtime metrics aggregation on top of .agent/history.jsonl."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel


class RuntimeMetricsSummary(BaseModel):
    """Aggregated execution quality and resource metrics from history.jsonl."""

    workflow_runs: int = 0
    completed_runs: int = 0
    total_tasks: int = 0
    completed_tasks: int = 0
    task_completion_rate: float = 0.0
    total_reviews: int = 0
    review_rejections: int = 0
    review_rejection_rate: float = 0.0
    total_retries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    total_latency_ms: float = 0.0


def aggregate_history(history_path: Path) -> RuntimeMetricsSummary:
    """Aggregate workflow_run records from a project's .agent/history.jsonl."""
    if not history_path.exists():
        return RuntimeMetricsSummary()

    runs = _load_workflow_runs(history_path)
    if not runs:
        return RuntimeMetricsSummary()

    completed_runs = sum(1 for r in runs if r.get("state") == "COMPLETED")
    total_tasks = 0
    completed_tasks = 0
    total_reviews = 0
    review_rejections = 0
    total_retries = 0
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0
    estimated_cost = 0.0
    total_latency = 0.0

    for run in runs:
        usage = run.get("usage") or {}
        input_tokens += int(usage.get("input_tokens") or 0)
        output_tokens += int(usage.get("output_tokens") or 0)
        total_tokens += int(usage.get("total_tokens") or 0)
        estimated_cost += float(run.get("estimated_cost_usd") or 0.0)
        total_latency += float(run.get("total_latency_ms") or 0.0)

        for tr in run.get("task_results") or []:
            total_tasks += 1
            if tr.get("success"):
                completed_tasks += 1
            attempts = max(1, int(tr.get("attempts") or 1))
            total_retries += attempts - 1
            verdict = tr.get("review_verdict")
            if verdict is not None:
                total_reviews += attempts
                review_rejections += attempts - 1
                if not verdict.get("approved"):
                    review_rejections += 1

        final_review = run.get("final_review")
        if final_review is not None:
            total_reviews += 1
            if not final_review.get("approved"):
                review_rejections += 1

    return RuntimeMetricsSummary(
        workflow_runs=len(runs),
        completed_runs=completed_runs,
        total_tasks=total_tasks,
        completed_tasks=completed_tasks,
        task_completion_rate=round(completed_tasks / total_tasks, 4) if total_tasks else 0.0,
        total_reviews=total_reviews,
        review_rejections=review_rejections,
        review_rejection_rate=(
            round(review_rejections / total_reviews, 4) if total_reviews else 0.0
        ),
        total_retries=total_retries,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        estimated_cost_usd=round(estimated_cost, 6),
        total_latency_ms=round(total_latency, 2),
    )


def _load_workflow_runs(history_path: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for line in history_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("event_type") == "workflow_run":
            runs.append(row)
    return runs
