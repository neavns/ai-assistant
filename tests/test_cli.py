"""Tests for agent.cli orchestrated interactive loop and Typer command."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel
from typer.testing import CliRunner

from agent.cli import app, run_interactive_session
from agent.config import AgentConfig
from agent.core.schemas import IntentDecision, Plan, ReviewVerdict, TaskResult, TaskSpec, WorkflowResult
from agent.core.state import WorkflowState
from agent.llm.base import LLMResponse, Message, StreamCallback, TokenUsage, ToolCall
from agent.persistence.telemetry import TelemetryLogger
from agent.tools.registry import ToolSpec


class _FakeLLMClient:
    def __init__(self, responses: list[LLMResponse | Exception]) -> None:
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
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if item.thoughts and on_thought:
            on_thought(item.thoughts)
        return item


class _FakeUI:
    def __init__(self, inputs: list[str | None]) -> None:
        self._inputs = list(inputs)
        self.workflow_results: list[WorkflowResult] = []
        self.plans: list[Plan] = []
        self.infos: list[str] = []
        self.errors: list[str] = []

    def show_welcome(self, *, model: str, project_root: Path, is_new: bool) -> None:
        pass

    def prompt_user(self) -> str | None:
        return self._inputs.pop(0) if self._inputs else None

    def prompt_clarification(self, question: str) -> str | None:
        return None

    def on_state_change(self, state: WorkflowState, detail: str = "") -> None:
        pass

    def on_plan_created(self, plan: Plan) -> None:
        self.plans.append(plan)

    def on_task_start(self, task: TaskSpec, index: int, total: int) -> None:
        pass

    def on_task_end(self, task: TaskSpec, result: TaskResult) -> None:
        pass

    def on_review_verdict(self, scope: str, verdict: ReviewVerdict) -> None:
        pass

    def on_step_start(self, step: int, max_steps: int) -> None:
        pass

    def on_thought(self, chunk: str) -> None:
        pass

    def on_text(self, chunk: str) -> None:
        pass

    def on_step_end(self) -> None:
        pass

    def on_tool_start(self, name: str, args: dict[str, Any]) -> None:
        pass

    def on_tool_end(self, name: str, output: str, is_error: bool) -> None:
        pass

    def show_workflow_result(self, result: WorkflowResult) -> None:
        self.workflow_results.append(result)

    def show_info(self, message: str) -> None:
        self.infos.append(message)

    def show_error(self, message: str) -> None:
        self.errors.append(message)


def test_interactive_session_runs_orchestrated_workflow(tmp_path: Path) -> None:
    proceed = IntentDecision(action="proceed")
    plan = Plan(
        objective="Create hello.txt",
        tasks=[TaskSpec(id="T1", description="Write hello.txt")],
    )
    approved = ReviewVerdict(approved=True, summary="Approved.")
    client = _FakeLLMClient(
        [
            LLMResponse(model="fake-model", text=proceed.model_dump_json(), parsed=proceed),
            LLMResponse(model="fake-model", text="Empty dir."),
            LLMResponse(model="fake-model", text=plan.model_dump_json(), parsed=plan),
            LLMResponse(
                model="fake-model",
                tool_calls=[
                    ToolCall(name="write_file", args={"path": "hello.txt", "content": "hi"})
                ],
                usage=TokenUsage(input_tokens=5, output_tokens=3, total_tokens=8),
            ),
            LLMResponse(model="fake-model", text="Wrote hello.txt."),
            # Task review + final review
            LLMResponse(model="fake-model", text="Verified hello.txt."),
            LLMResponse(model="fake-model", text=approved.model_dump_json(), parsed=approved),
            LLMResponse(model="fake-model", text="All acceptance criteria met."),
            LLMResponse(model="fake-model", text=approved.model_dump_json(), parsed=approved),
        ]
    )
    config = AgentConfig(model="fake-model", api_key="key", project_root=tmp_path)
    telemetry = TelemetryLogger(tmp_path)
    ui = _FakeUI(["create hello.txt", "/clear", "/exit"])

    run_interactive_session(config=config, client=client, telemetry=telemetry, ui=ui)

    assert (tmp_path / "hello.txt").read_text(encoding="utf-8") == "hi"
    assert len(ui.plans) == 1
    assert len(ui.workflow_results) == 1
    assert ui.workflow_results[0].state == WorkflowState.COMPLETED


def test_interactive_session_reports_errors_and_continues(tmp_path: Path) -> None:
    config = AgentConfig(model="fake-model", api_key="key", project_root=tmp_path)
    client = _FakeLLMClient([RuntimeError("network error")])
    telemetry = TelemetryLogger(tmp_path)
    ui = _FakeUI(["failing prompt", None])

    run_interactive_session(config=config, client=client, telemetry=telemetry, ui=ui)

    assert ui.errors == ["network error"]


def test_cli_help() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "--project" in result.output
    assert "--new" in result.output


def test_cli_exits_nonzero_without_api_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    runner = CliRunner()
    result = runner.invoke(app, ["--project", str(tmp_path)])
    assert result.exit_code == 1
    assert "Missing API key" in result.output
