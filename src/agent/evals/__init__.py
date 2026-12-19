"""Automated evaluation suite, runtime metrics, and baseline comparison."""

from agent.evals.metrics import RuntimeMetricsSummary, aggregate_history
from agent.evals.runner import (
    BaselineDiff,
    CaseEvalResult,
    EvalReport,
    compare_reports,
    load_report,
    run_eval_suite,
    save_report,
)

__all__ = [
    "BaselineDiff",
    "CaseEvalResult",
    "EvalReport",
    "RuntimeMetricsSummary",
    "aggregate_history",
    "compare_reports",
    "load_report",
    "run_eval_suite",
    "save_report",
]
