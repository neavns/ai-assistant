"""Regression and model-comparison evaluation runner."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from agent.agents.orchestrator import OrchestratorAgent, WorkflowObserver
from agent.agents.reviewer import ReviewerAgent
from agent.agents.worker import WorkerAgent
from agent.config import AgentConfig
from agent.core.schemas import add_usage
from agent.evals.cases.dataset import EvalCase
from agent.llm.base import LLMClient, TokenUsage
from agent.persistence.store import ProjectStore
from agent.persistence.telemetry import TelemetryLogger, estimate_cost_usd
from agent.prompts import orchestrator as orch_prompts
from agent.prompts import reviewer as rev_prompts
from agent.prompts import worker as worker_prompts
from agent.tools.shell import execute_command


class CaseEvalResult(BaseModel):
    """Outcome of running one EvalCase end-to-end plus deterministic verification."""

    case_id: str
    case_name: str
    workflow_state: str
    tasks_total: int = 0
    tasks_completed: int = 0
    retries: int = 0
    review_rejections: int = 0
    test_passed: bool = False
    verify_output: str = ""
    usage: TokenUsage = Field(default_factory=TokenUsage)
    estimated_cost_usd: float | None = None
    latency_ms: float = 0.0


class EvalReport(BaseModel):
    """Versioned evaluation report tracking model, prompts, and aggregate metrics."""

    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    provider: str
    model: str
    orchestrator_prompt_version: str = orch_prompts.PROMPT_VERSION
    worker_prompt_version: str = worker_prompts.PROMPT_VERSION
    reviewer_prompt_version: str = rev_prompts.PROMPT_VERSION
    evaluation_score: float = 0.0
    pass_rate: float = 0.0
    task_completion_rate: float = 0.0
    review_rejection_rate: float = 0.0
    total_retries: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float | None = None
    total_latency_ms: float = 0.0
    cases: list[CaseEvalResult] = Field(default_factory=list)


class BaselineDiff(BaseModel):
    """Metric deltas comparing a current EvalReport against a baseline."""

    current_model: str
    baseline_model: str
    score_delta: float
    pass_rate_delta: float
    retries_delta: int
    tokens_delta: int
    latency_ms_delta: float
    regressions: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)


def run_eval_suite(
    cases: list[EvalCase],
    *,
    config: AgentConfig,
    client: LLMClient,
    observer: WorkflowObserver | None = None,
    on_case_start: Callable[[EvalCase, int, int], None] | None = None,
    on_case_end: Callable[[CaseEvalResult], None] | None = None,
) -> EvalReport:
    """Execute all EvalCases in isolated temp directories and aggregate metrics."""
    results: list[CaseEvalResult] = []
    total = len(cases)
    for idx, case in enumerate(cases, start=1):
        if on_case_start:
            on_case_start(case, idx, total)
        res = _run_single_case(case, config=config, client=client, observer=observer)
        results.append(res)
        if on_case_end:
            on_case_end(res)

    return _build_report(config, results)


def _run_single_case(
    case: EvalCase,
    *,
    config: AgentConfig,
    client: LLMClient,
    observer: WorkflowObserver | None = None,
) -> CaseEvalResult:
    with tempfile.TemporaryDirectory(prefix=f"eval_{case.id}_") as tmp_dir:
        case_root = Path(tmp_dir)
        for rel_path, content in case.fixture_files.items():
            target = case_root / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        case_cfg = config.model_copy(update={"project_root": case_root})
        telemetry = TelemetryLogger(case_root)
        store = ProjectStore(case_root)
        orch = OrchestratorAgent(
            config=case_cfg,
            client=client,
            worker=WorkerAgent(
                config=case_cfg, client=client, telemetry=telemetry, observer=observer
            ),
            reviewer=ReviewerAgent(
                config=case_cfg, client=client, telemetry=telemetry, observer=observer
            ),
            store=store,
            telemetry=telemetry,
            observer=observer,
        )
        try:
            wf = orch.run(case.prompt)
        except Exception as exc:
            return CaseEvalResult(
                case_id=case.id,
                case_name=case.name,
                workflow_state="FAILED",
                test_passed=False,
                verify_output=f"Workflow error: {exc}",
            )

        verify_out = execute_command(
            case_root,
            case.verify_command,
            timeout_seconds=case_cfg.command_timeout_seconds,
            max_chars=case_cfg.max_output_chars,
        )
        passed = verify_out.splitlines()[0].strip() == "exit_code: 0" if verify_out else False

        retries = sum(max(0, tr.attempts - 1) for tr in wf.task_results)
        rejections = sum(
            (tr.attempts - 1) + (1 if tr.review_verdict and not tr.review_verdict.approved else 0)
            for tr in wf.task_results
        )
        if wf.final_review and not wf.final_review.approved:
            rejections += 1

        return CaseEvalResult(
            case_id=case.id,
            case_name=case.name,
            workflow_state=wf.state,
            tasks_total=len(wf.task_results),
            tasks_completed=sum(1 for tr in wf.task_results if tr.success),
            retries=retries,
            review_rejections=rejections,
            test_passed=passed,
            verify_output=verify_out,
            usage=wf.usage,
            estimated_cost_usd=wf.estimated_cost_usd,
            latency_ms=wf.total_latency_ms,
        )


def _build_report(config: AgentConfig, results: list[CaseEvalResult]) -> EvalReport:
    n = len(results)
    passed = sum(1 for r in results if r.test_passed)
    tasks_total = sum(r.tasks_total for r in results)
    tasks_done = sum(r.tasks_completed for r in results)
    total_retries = sum(r.retries for r in results)
    total_rejections = sum(r.review_rejections for r in results)
    total_reviews = tasks_total + total_retries + n

    agg_usage = TokenUsage()
    for r in results:
        agg_usage = add_usage(agg_usage, r.usage)
    pass_rate = round(passed / n, 4) if n else 0.0

    return EvalReport(
        provider=config.provider,
        model=config.model,
        evaluation_score=pass_rate,
        pass_rate=pass_rate,
        task_completion_rate=round(tasks_done / tasks_total, 4) if tasks_total else 0.0,
        review_rejection_rate=(
            round(total_rejections / total_reviews, 4) if total_reviews else 0.0
        ),
        total_retries=total_retries,
        total_tokens=agg_usage.total_tokens,
        estimated_cost_usd=estimate_cost_usd(
            config.model, agg_usage.input_tokens, agg_usage.output_tokens
        ),
        total_latency_ms=round(sum(r.latency_ms for r in results), 2),
        cases=results,
    )


def compare_reports(current: EvalReport, baseline: EvalReport) -> BaselineDiff:
    """Compute metric deltas and per-case regressions/improvements against a baseline."""
    base_by_id = {c.case_id: c for c in baseline.cases}
    regressions: list[str] = []
    improvements: list[str] = []
    for case in current.cases:
        prev = base_by_id.get(case.case_id)
        if prev is None:
            continue
        if prev.test_passed and not case.test_passed:
            regressions.append(case.case_id)
        elif not prev.test_passed and case.test_passed:
            improvements.append(case.case_id)

    return BaselineDiff(
        current_model=current.model,
        baseline_model=baseline.model,
        score_delta=round(current.evaluation_score - baseline.evaluation_score, 4),
        pass_rate_delta=round(current.pass_rate - baseline.pass_rate, 4),
        retries_delta=current.total_retries - baseline.total_retries,
        tokens_delta=current.total_tokens - baseline.total_tokens,
        latency_ms_delta=round(current.total_latency_ms - baseline.total_latency_ms, 2),
        regressions=regressions,
        improvements=improvements,
    )


def save_report(report: EvalReport, path: Path) -> None:
    """Persist an EvalReport to disk as pretty-printed JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")


def load_report(path: Path) -> EvalReport:
    """Load a previously saved EvalReport from JSON."""
    return EvalReport.model_validate_json(path.read_text(encoding="utf-8"))
