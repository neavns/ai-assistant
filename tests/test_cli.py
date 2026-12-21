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
        self.received_messages: list[list[Message]] = []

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
        self.received_messages.append(list(messages))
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

    def show_welcome(
        self,
        *,
        model: str,
        project_root: Path,
        is_new: bool,
        context_window: int | None = None,
    ) -> None:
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
            # Empty dir skips inspect_codebase; 1-task root plan skips duplicate FINAL_REVIEW
            LLMResponse(model="fake-model", text=plan.model_dump_json(), parsed=plan),
            LLMResponse(
                model="fake-model",
                tool_calls=[
                    ToolCall(name="write_file", args={"path": "hello.txt", "content": "hi"})
                ],
                usage=TokenUsage(input_tokens=5, output_tokens=3, total_tokens=8),
            ),
            LLMResponse(model="fake-model", text="Wrote hello.txt."),
            # Single-task 1-shot diff review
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
    # Verbatim session transcript should exist on disk even after /clear
    session_files = list((tmp_path / ".agent" / "sessions").glob("*.jsonl"))
    assert len(session_files) == 1
    assert "create hello.txt" in session_files[0].read_text(encoding="utf-8")


def test_thoughts_persisted_verbatim_and_never_reinjected_into_prompts(tmp_path: Path) -> None:
    proceed = IntentDecision(action="proceed")
    plan = Plan(objective="Write hi", tasks=[TaskSpec(id="T1", description="Write hi.txt")])
    approved = ReviewVerdict(approved=True, summary="Approved.")
    secret_thought = "PRIVATE_RAW_THOUGHT_DO_NOT_REINJECT"
    client = _FakeLLMClient(
        [
            LLMResponse(model="fake-model", text=proceed.model_dump_json(), parsed=proceed, thoughts=secret_thought),
            LLMResponse(model="fake-model", text=plan.model_dump_json(), parsed=plan),
            LLMResponse(
                model="fake-model",
                thoughts=secret_thought,
                tool_calls=[ToolCall(name="write_file", args={"path": "hi.txt", "content": "hi"})],
            ),
            LLMResponse(model="fake-model", text="Done."),
            LLMResponse(model="fake-model", text=approved.model_dump_json(), parsed=approved),
        ]
    )
    config = AgentConfig(model="fake-model", api_key="key", project_root=tmp_path)
    ui = _FakeUI(["write hi.txt", "/exit"])

    run_interactive_session(config=config, client=client, telemetry=TelemetryLogger(tmp_path), ui=ui)

    # Raw thoughts must be persisted on disk...
    session_files = list((tmp_path / ".agent" / "sessions").glob("*.jsonl"))
    assert len(session_files) == 1
    assert secret_thought in session_files[0].read_text(encoding="utf-8")
    # ...and must NEVER appear in any prompt sent to the model.
    for call_msgs in client.received_messages:
        for msg in call_msgs:
            assert secret_thought not in msg.content
            for tr in msg.tool_results:
                assert secret_thought not in tr.output


def test_interactive_session_shows_unfinished_work_banner_on_restart(tmp_path: Path) -> None:
    from agent.persistence.store import ProjectStore

    store = ProjectStore(tmp_path)
    plan = Plan(
        objective="Build API",
        tasks=[TaskSpec(id="T1", description="Step 1"), TaskSpec(id="T2", description="Step 2")],
    )
    failed = WorkflowResult(
        state=WorkflowState.FAILED,
        objective="Build API",
        plan=plan,
        task_results=[
            TaskResult(task_id="T1", success=True, summary="Step 1 done"),
            TaskResult(task_id="T2", success=False, summary="Tests failed"),
        ],
        summary="Task T2 failed",
    )
    store.update_from_workflow("Build API", failed)

    config = AgentConfig(model="fake-model", api_key="key", project_root=tmp_path)
    ui = _FakeUI(["/exit"])
    run_interactive_session(
        config=config, client=_FakeLLMClient([]), telemetry=TelemetryLogger(tmp_path), ui=ui, store=store
    )

    assert any("Unfinished work: Build API" in info and "continue" in info for info in ui.infos)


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
