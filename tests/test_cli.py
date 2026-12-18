"""Tests for agent.cli interactive loop and Typer command."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel
from typer.testing import CliRunner

from agent.cli import app, run_interactive_session
from agent.config import AgentConfig
from agent.core.loop import LoopResult
from agent.llm.base import LLMResponse, Message, StreamCallback, TokenUsage, ToolCall
from agent.persistence.telemetry import TelemetryLogger
from agent.tools.registry import ToolSpec


class _FakeLLMClient:
    def __init__(self, responses: list[LLMResponse | Exception]) -> None:
        self._responses = list(responses)
        self.received_histories: list[list[Message]] = []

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
        self.received_histories.append(list(messages))
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if item.thoughts and on_thought:
            on_thought(item.thoughts)
        return item


class _FakeUI:
    def __init__(self, inputs: list[str | None]) -> None:
        self._inputs = list(inputs)
        self.results: list[LoopResult] = []
        self.thoughts: list[str] = []
        self.tools_run: list[str] = []
        self.infos: list[str] = []
        self.errors: list[str] = []

    def show_welcome(self, *, model: str, project_root: Path, is_new: bool) -> None:
        pass

    def prompt_user(self) -> str | None:
        return self._inputs.pop(0) if self._inputs else None

    def on_step_start(self, step: int, max_steps: int) -> None:
        pass

    def on_thought(self, chunk: str) -> None:
        self.thoughts.append(chunk)

    def on_text(self, chunk: str) -> None:
        pass

    def on_step_end(self) -> None:
        pass

    def on_tool_start(self, name: str, args: dict[str, Any]) -> None:
        self.tools_run.append(name)

    def on_tool_end(self, name: str, output: str, is_error: bool) -> None:
        pass

    def show_result(self, result: LoopResult) -> None:
        self.results.append(result)

    def show_info(self, message: str) -> None:
        self.infos.append(message)

    def show_error(self, message: str) -> None:
        self.errors.append(message)


def _text_resp(text: str) -> LLMResponse:
    return LLMResponse(
        text=text,
        model="fake-model",
        usage=TokenUsage(input_tokens=5, output_tokens=3, total_tokens=8),
        latency_ms=10.0,
    )


def test_interactive_session_writes_files_and_clears(tmp_path: Path) -> None:
    config = AgentConfig(model="fake-model", api_key="key", project_root=tmp_path)
    client = _FakeLLMClient(
        [
            LLMResponse(
                model="fake-model",
                thoughts="Writing hello.txt",
                tool_calls=[
                    ToolCall(name="write_file", args={"path": "hello.txt", "content": "hi"})
                ],
            ),
            _text_resp("Wrote hello.txt."),
            _text_resp("fresh"),
        ]
    )
    telemetry = TelemetryLogger(tmp_path)
    ui = _FakeUI(["create hello.txt", "/clear", "hello again", "/exit"])

    run_interactive_session(config=config, client=client, telemetry=telemetry, ui=ui)

    assert (tmp_path / "hello.txt").read_text(encoding="utf-8") == "hi"
    assert ui.thoughts == ["Writing hello.txt"]
    assert ui.tools_run == ["write_file"]
    assert [r.final_text for r in ui.results] == ["Wrote hello.txt.", "fresh"]
    assert len(client.received_histories[-1]) == 1


def test_interactive_session_rolls_back_history_on_error(tmp_path: Path) -> None:
    config = AgentConfig(model="fake-model", api_key="key", project_root=tmp_path)
    client = _FakeLLMClient([RuntimeError("network error"), _text_resp("recovered")])
    telemetry = TelemetryLogger(tmp_path)
    ui = _FakeUI(["bad turn", "good turn", None])

    run_interactive_session(config=config, client=client, telemetry=telemetry, ui=ui)

    assert ui.errors == ["network error"]
    assert [r.final_text for r in ui.results] == ["recovered"]
    assert len(client.received_histories[1]) == 1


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
