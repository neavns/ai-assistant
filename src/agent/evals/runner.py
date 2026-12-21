"""Regression and model-comparison evaluation runner."""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from agent import __version__ as APP_VERSION

from agent.agents.orchestrator import OrchestratorAgent, WorkflowObserver
from agent.agents.reviewer import ReviewerAgent
from agent.agents.worker import WorkerAgent
from agent.config import AgentConfig
from agent.core.schemas import add_usage
from agent.evals.cases.dataset import EvalCase
from agent.llm.base import LLMClient, TokenUsage
from agent.llm.factory import RoleClients
from agent.persistence.store import ProjectStore
from agent.persistence.telemetry import TelemetryLogger, add_costs
from agent.persistence.transcript import TranscriptLogger
from agent.prompts import compaction as comp_prompts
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
    total_turns: int = 0
    total_llm_calls: int = 0
    test_passed: bool = False
    verify_output: str = ""
    usage: TokenUsage = Field(default_factory=TokenUsage)
    estimated_cost_usd: float | None = None
    latency_ms: float = 0.0
    peak_context_load_pct: float = 0.0
    compaction_count: int = 0
    tokens_saved_by_compaction: int = 0


class EvalReport(BaseModel):
    """Versioned evaluation report tracking model, prompts, and aggregate metrics."""

    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    provider: str
    model: str
    role_models: dict[str, str] = Field(default_factory=dict)
    app_version: str = ""
    git_commit: str = ""
    git_branch: str = ""
    git_dirty: bool = False
    orchestrator_prompt_version: str = orch_prompts.PROMPT_VERSION
    worker_prompt_version: str = worker_prompts.PROMPT_VERSION
    reviewer_prompt_version: str = rev_prompts.PROMPT_VERSION
    compaction_prompt_version: str = comp_prompts.PROMPT_VERSION
    evaluation_score: float = 0.0
    pass_rate: float = 0.0
    task_completion_rate: float = 0.0
    review_rejection_rate: float = 0.0
    total_retries: int = 0
    total_turns: int = 0
    avg_turns_per_case: float = 0.0
    total_llm_calls: int = 0
    avg_llm_calls_per_case: float = 0.0
    total_tokens: int = 0
    estimated_cost_usd: float | None = None
    total_latency_ms: float = 0.0
    peak_context_load_pct: float = 0.0
    total_compactions: int = 0
    tokens_saved_by_compaction: int = 0
    cases: list[CaseEvalResult] = Field(default_factory=list)


class BaselineDiff(BaseModel):
    """Metric deltas comparing a current EvalReport against a baseline."""

    current_model: str
    baseline_model: str
    score_delta: float
    pass_rate_delta: float
    retries_delta: int
    turns_delta: int = 0
    llm_calls_delta: int = 0
    tokens_delta: int
    latency_ms_delta: float
    regressions: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)


def run_eval_suite(
    cases: list[EvalCase],
    *,
    config: AgentConfig,
    client: LLMClient,
    role_clients: RoleClients | None = None,
    runs: int = 1,
    observer: WorkflowObserver | None = None,
    on_case_start: Callable[[EvalCase, int, int], None] | None = None,
    on_case_end: Callable[[CaseEvalResult], None] | None = None,
) -> EvalReport:
    """Execute all EvalCases (optionally repeated `runs` times) and aggregate metrics."""
    results: list[CaseEvalResult] = []
    repeat_count = max(1, runs)
    total = len(cases) * repeat_count
    idx = 0
    for run_num in range(1, repeat_count + 1):
        for case in cases:
            idx += 1
            if on_case_start:
                on_case_start(case, idx, total)
            res = _run_single_case(
                case,
                config=config,
                client=client,
                role_clients=role_clients,
                observer=observer,
                case_id_override=f"{case.id}#{run_num}" if repeat_count > 1 else None,
            )
            results.append(res)
            if on_case_end:
                on_case_end(res)

    return _build_report(config, results)


def _run_single_case(
    case: EvalCase,
    *,
    config: AgentConfig,
    client: LLMClient,
    role_clients: RoleClients | None = None,
    observer: WorkflowObserver | None = None,
    case_id_override: str | None = None,
) -> CaseEvalResult:
    case_id = case_id_override or case.id
    with tempfile.TemporaryDirectory(prefix=f"eval_{case.id}_") as tmp_dir:
        case_root = Path(tmp_dir)
        for rel_path, content in case.fixture_files.items():
            target = case_root / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        case_cfg = config.model_copy(update={"project_root": case_root})
        orch_client = role_clients.orchestrator if role_clients else client
        worker_client = role_clients.worker if role_clients else client
        reviewer_client = role_clients.reviewer if role_clients else client
        compaction_client = role_clients.compaction if role_clients else None
        telemetry = TelemetryLogger(case_root)
        store = ProjectStore(case_root)
        transcript = TranscriptLogger(case_root, session_id=store.get_or_create_session_id())
        orch = OrchestratorAgent(
            config=case_cfg,
            client=orch_client,
            worker=WorkerAgent(
                config=case_cfg.for_role("worker"),
                client=worker_client,
                compaction_client=compaction_client,
                telemetry=telemetry,
                transcript=transcript,
                observer=observer,
            ),
            reviewer=ReviewerAgent(
                config=case_cfg.for_role("reviewer"),
                client=reviewer_client,
                telemetry=telemetry,
                transcript=transcript,
                observer=observer,
            ),
            store=store,
            telemetry=telemetry,
            transcript=transcript,
            observer=observer,
        )

        prior_summaries: list[str] = []
        agg_usage = TokenUsage()
        agg_cost: float | None = None
        agg_latency = 0.0
        agg_turns = 0
        agg_calls = 0
        tasks_total = 0
        tasks_completed = 0
        retries = 0
        rejections = 0
        peak_ctx_pct = 0.0
        compaction_count = 0
        tokens_saved = 0
        last_state = "FAILED"

        for prompt in case.all_prompts:
            try:
                wf = orch.run(prompt, prior_summaries=prior_summaries, skip_intent=True)
            except Exception as exc:
                return CaseEvalResult(
                    case_id=case_id,
                    case_name=case.name,
                    workflow_state="FAILED",
                    test_passed=False,
                    verify_output=f"Workflow error: {exc}",
                )
            last_state = wf.state
            if wf.objective:
                prior_summaries.append(wf.objective)
            agg_usage = add_usage(agg_usage, wf.usage)
            agg_cost = add_costs(agg_cost, wf.estimated_cost_usd)
            agg_latency += wf.total_latency_ms
            agg_turns += wf.total_turns
            agg_calls += wf.total_llm_calls
            tasks_total += len(wf.task_results)
            tasks_completed += sum(1 for tr in wf.task_results if tr.success)
            retries += sum(max(0, tr.attempts - 1) for tr in wf.task_results)
            rejections += sum(
                (tr.attempts - 1) + (1 if tr.review_verdict and not tr.review_verdict.approved else 0)
                for tr in wf.task_results
            )
            if wf.final_review and not wf.final_review.approved:
                rejections += 1
            peak_ctx_pct = max(peak_ctx_pct, wf.peak_context_load_pct)
            compaction_count += wf.compaction_count
            tokens_saved += wf.tokens_saved_by_compaction

        verify_out = execute_command(
            case_root,
            case.verify_command,
            timeout_seconds=case_cfg.command_timeout_seconds,
            max_chars=case_cfg.max_output_chars,
        )
        passed = verify_out.splitlines()[0].strip() == "exit_code: 0" if verify_out else False

        return CaseEvalResult(
            case_id=case_id,
            case_name=case.name,
            workflow_state=last_state,
            tasks_total=tasks_total,
            tasks_completed=tasks_completed,
            retries=retries,
            review_rejections=rejections,
            total_turns=agg_turns,
            total_llm_calls=agg_calls,
            test_passed=passed,
            verify_output=verify_out,
            usage=agg_usage,
            estimated_cost_usd=agg_cost,
            latency_ms=round(agg_latency, 2),
            peak_context_load_pct=round(peak_ctx_pct, 2),
            compaction_count=compaction_count,
            tokens_saved_by_compaction=tokens_saved,
        )


def _build_report(config: AgentConfig, results: list[CaseEvalResult]) -> EvalReport:
    n = len(results)
    passed = sum(1 for r in results if r.test_passed)
    tasks_total = sum(r.tasks_total for r in results)
    tasks_done = sum(r.tasks_completed for r in results)
    total_retries = sum(r.retries for r in results)
    total_turns = sum(r.total_turns for r in results)
    total_llm_calls = sum(r.total_llm_calls for r in results)
    total_rejections = sum(r.review_rejections for r in results)
    total_reviews = tasks_total + total_retries + n

    agg_usage = TokenUsage()
    total_cost: float | None = None
    for r in results:
        agg_usage = add_usage(agg_usage, r.usage)
        total_cost = add_costs(total_cost, r.estimated_cost_usd)
    pass_rate = round(passed / n, 4) if n else 0.0
    git_commit, git_branch, git_dirty = _detect_git_info()

    return EvalReport(
        provider=config.provider,
        model=config.model,
        role_models=config.role_model_summary(),
        app_version=APP_VERSION,
        git_commit=git_commit,
        git_branch=git_branch,
        git_dirty=git_dirty,
        evaluation_score=pass_rate,
        pass_rate=pass_rate,
        task_completion_rate=round(tasks_done / tasks_total, 4) if tasks_total else 0.0,
        review_rejection_rate=(
            round(total_rejections / total_reviews, 4) if total_reviews else 0.0
        ),
        total_retries=total_retries,
        total_turns=total_turns,
        avg_turns_per_case=round(total_turns / n, 2) if n else 0.0,
        total_llm_calls=total_llm_calls,
        avg_llm_calls_per_case=round(total_llm_calls / n, 2) if n else 0.0,
        total_tokens=agg_usage.total_tokens,
        estimated_cost_usd=total_cost,
        total_latency_ms=round(sum(r.latency_ms for r in results), 2),
        peak_context_load_pct=round(max((r.peak_context_load_pct for r in results), default=0.0), 2),
        total_compactions=sum(r.compaction_count for r in results),
        tokens_saved_by_compaction=sum(r.tokens_saved_by_compaction for r in results),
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
        turns_delta=current.total_turns - baseline.total_turns,
        llm_calls_delta=current.total_llm_calls - baseline.total_llm_calls,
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


def _detect_git_info() -> tuple[str, str, bool]:
    """Return (short_sha, branch, is_dirty) for the repo, or ('', '', False) if unavailable."""
    repo_root = Path(__file__).resolve().parents[3]
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=2,
        )
        if sha.returncode != 0:
            return "", "", False
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=2,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=2,
        )
        return sha.stdout.strip(), branch.stdout.strip(), bool(dirty.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        return "", "", False
