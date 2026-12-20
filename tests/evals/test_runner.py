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
            # skip_intent=True skips classify_intent; 1-task root plan skips duplicate FINAL_REVIEW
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
            # Single-task 1-shot diff+verify review
            LLMResponse(model="gemini-2.5-flash", text=approved.model_dump_json(), parsed=approved),
        ]
    )
    cfg = AgentConfig(model="gemini-2.5-flash", api_key="key", project_root=tmp_path)

    report = run_eval_suite([case], config=cfg, client=client)

    assert report.evaluation_score == 1.0
    assert report.pass_rate == 1.0
    assert report.cases[0].test_passed is True
    assert report.cases[0].total_turns == 5
    assert report.cases[0].total_llm_calls == 5
    assert report.avg_turns_per_case == 5.0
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
        total_turns=20,
        total_llm_calls=20,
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
        total_turns=12,
        total_llm_calls=12,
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
    assert diff.turns_delta == -8
    assert diff.llm_calls_delta == -8
    assert diff.tokens_delta == -200
    assert diff.regressions == ["c1"]
    assert diff.improvements == ["c2"]


def test_eval_cli_help_and_metrics(tmp_path: Path) -> None:
    runner = CliRunner()
    assert runner.invoke(eval_app, ["--help"]).exit_code == 0
    res = runner.invoke(eval_app, ["metrics", "--project", str(tmp_path)])
    assert res.exit_code == 0
    assert "Runtime Metrics Summary" in res.output


def test_builtin_dataset_has_12_unique_cases_and_supports_multi_turn_and_runs(
    tmp_path: Path,
) -> None:
    import sys
    from agent.evals.cases.extended import EvalCase

    all_cases = get_cases()
    assert len(all_cases) == 12
    assert len({c.id for c in all_cases}) == 12

    multi = EvalCase(
        id="multi_turn_demo",
        name="Two-step module creation",
        prompt="Create a.py with X = 1",
        follow_up_prompts=["Add Y = 2 to a.py"],
        fixture_files={},
        verify_command=f'"{sys.executable}" -c "import a; assert a.X == 1 and a.Y == 2"',
    )
    p1 = Plan(objective="Create a.py", tasks=[TaskSpec(id="T1", description="Write X")])
    p2 = Plan(objective="Add Y", tasks=[TaskSpec(id="T1", description="Add Y")])
    ok = ReviewVerdict(approved=True, summary="ok")

    def _one_run_responses() -> list[LLMResponse]:
        return [
            # Turn 1 (empty dir -> skips inspect)
            LLMResponse(model="gemini-2.5-flash", text=p1.model_dump_json(), parsed=p1),
            LLMResponse(
                model="gemini-2.5-flash",
                tool_calls=[ToolCall(name="write_file", args={"path": "a.py", "content": "X = 1\n"})],
            ),
            LLMResponse(model="gemini-2.5-flash", text="Wrote X."),
            LLMResponse(model="gemini-2.5-flash", text=ok.model_dump_json(), parsed=ok),
            # Turn 2 (non-empty dir -> inspect + plan + edit + 1-shot diff review)
            LLMResponse(model="gemini-2.5-flash", text="Found a.py."),
            LLMResponse(model="gemini-2.5-flash", text=p2.model_dump_json(), parsed=p2),
            LLMResponse(
                model="gemini-2.5-flash",
                tool_calls=[
                    ToolCall(name="write_file", args={"path": "a.py", "content": "X = 1\nY = 2\n"})
                ],
            ),
            LLMResponse(model="gemini-2.5-flash", text="Added Y."),
            LLMResponse(model="gemini-2.5-flash", text=ok.model_dump_json(), parsed=ok),
        ]

    client = _ScriptedClient(_one_run_responses() + _one_run_responses())
    cfg = AgentConfig(model="gemini-2.5-flash", api_key="key", project_root=tmp_path)

    report = run_eval_suite([multi], config=cfg, client=client, runs=2)

    assert len(report.cases) == 2
    assert [c.case_id for c in report.cases] == ["multi_turn_demo#1", "multi_turn_demo#2"]
    assert report.pass_rate == 1.0
    assert report.role_models["orchestrator"] == "genai:gemini-2.5-flash"
    assert report.app_version == "0.1.0"
    assert len(report.git_commit) >= 7
