"""Offline tests for EvalCase runner, deterministic verification, and baseline diffs."""

from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel
from typer.testing import CliRunner

from agent.config import AgentConfig
from agent.core.schemas import IntentDecision, Plan, ReviewVerdict, TaskSpec
from agent.evals.cases.dataset import get_cases
from agent.evals.cli import app as eval_app
from agent.evals.runner import (
    CaseEvalResult,
    EvalReport,
    compare_reports,
    load_report,
    run_eval_suite,
    save_report,
)
from agent.llm.base import LLMResponse, Message, StreamCallback, TokenUsage, ToolCall
from agent.tools.registry import ToolSpec


class _ScriptedClient:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)

    def generate(
        self,
        messages: Sequence[Message],
        *,
        system_instruction: str | None = None,
        response_schema: type[BaseModel] | None = None,
        tools: Sequence[ToolSpec] | None = None,
        on_thought: StreamCallback | None = None,
        on_text: StreamCallback | None = None,
    ) -> LLMResponse:
        return self._responses.pop(0)


def test_run_eval_suite_executes_case_and_verifies_pytest(tmp_path: Path) -> None:
    case = get_cases(["fix_failing_test"])[0]
    proceed = IntentDecision(action="proceed")
    plan = Plan(
        objective="Fix slugify",
        acceptance_criteria=["pytest passes"],
        tasks=[TaskSpec(id="T1", description="Fix slugify.py")],
    )
    approved = ReviewVerdict(approved=True, summary="All tests pass.")
    fixed_slugify = (
        "import re\n\n"
        "def slugify(text: str) -> str:\n"
        "    cleaned = re.sub(r'[^a-z0-9]+', '-', text.strip().lower())\n"
        "    return cleaned.strip('-')\n"
    )
    client = _ScriptedClient(
        [
            LLMResponse(model="gemini-2.5-flash", text=proceed.model_dump_json(), parsed=proceed),
            LLMResponse(model="gemini-2.5-flash", text="Found slugify.py and test_slugify.py."),
            LLMResponse(model="gemini-2.5-flash", text=plan.model_dump_json(), parsed=plan),
            LLMResponse(
                model="gemini-2.5-flash",
                tool_calls=[
                    ToolCall(
                        name="write_file",
                        args={"path": "slugify.py", "content": fixed_slugify},
                    )
                ],
                usage=TokenUsage(input_tokens=50, output_tokens=30, total_tokens=80),
                latency_ms=25.0,
            ),
            LLMResponse(model="gemini-2.5-flash", text="Fixed slugify.py."),
            # Task review + Final review
            LLMResponse(model="gemini-2.5-flash", text="Verified tests."),
            LLMResponse(model="gemini-2.5-flash", text=approved.model_dump_json(), parsed=approved),
            LLMResponse(model="gemini-2.5-flash", text="All criteria met."),
            LLMResponse(model="gemini-2.5-flash", text=approved.model_dump_json(), parsed=approved),
        ]
    )
    cfg = AgentConfig(model="gemini-2.5-flash", api_key="key", project_root=tmp_path)

    report = run_eval_suite([case], config=cfg, client=client)

    assert report.evaluation_score == 1.0
    assert report.pass_rate == 1.0
    assert report.cases[0].test_passed is True
    assert report.total_tokens == 80

    out_path = tmp_path / "report.json"
    save_report(report, out_path)
    loaded = load_report(out_path)
    assert loaded.evaluation_score == 1.0
    assert loaded.model == "gemini-2.5-flash"


def test_compare_reports_detects_regressions_and_improvements() -> None:
    baseline = EvalReport(
        provider="genai",
        model="model-a",
        evaluation_score=0.5,
        pass_rate=0.5,
        total_retries=2,
        total_tokens=1000,
        total_latency_ms=2000.0,
        cases=[
            CaseEvalResult(case_id="c1", case_name="C1", workflow_state="COMPLETED", test_passed=True),
            CaseEvalResult(case_id="c2", case_name="C2", workflow_state="FAILED", test_passed=False),
        ],
    )
    current = EvalReport(
        provider="local",
        model="model-b",
        evaluation_score=0.5,
        pass_rate=0.5,
        total_retries=1,
        total_tokens=800,
        total_latency_ms=1500.0,
        cases=[
            CaseEvalResult(case_id="c1", case_name="C1", workflow_state="FAILED", test_passed=False),
            CaseEvalResult(case_id="c2", case_name="C2", workflow_state="COMPLETED", test_passed=True),
        ],
    )

    diff = compare_reports(current, baseline)
    assert diff.score_delta == 0.0
    assert diff.retries_delta == -1
    assert diff.tokens_delta == -200
    assert diff.regressions == ["c1"]
    assert diff.improvements == ["c2"]


def test_eval_cli_help_and_metrics(tmp_path: Path) -> None:
    runner = CliRunner()
    assert runner.invoke(eval_app, ["--help"]).exit_code == 0
    res = runner.invoke(eval_app, ["metrics", "--project", str(tmp_path)])
    assert res.exit_code == 0
    assert "Runtime Metrics Summary" in res.output
