"""Tests for WorkerAgent fresh-context execution."""

from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from agent.agents.worker import WorkerAgent
from agent.config import AgentConfig
from agent.core.schemas import Plan, TaskSpec
from agent.llm.base import LLMResponse, Message, StreamCallback, TokenUsage, ToolCall
from agent.tools.registry import ToolSpec


class _ScriptedClient:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.seen_messages: list[list[Message]] = []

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
        self.seen_messages.append(list(messages))
        return self._responses.pop(0)


def test_worker_starts_fresh_per_task_and_writes_files(tmp_path: Path) -> None:
    plan = Plan(
        objective="Build greeting module",
        acceptance_criteria=["greet() returns hello"],
        tasks=[
            TaskSpec(id="T1", description="Create greet.py"),
            TaskSpec(id="T2", description="Create test_greet.py", dependencies=["T1"]),
        ],
    )
    client = _ScriptedClient(
        [
            LLMResponse(
                model="neon-test",
                tool_calls=[
                    ToolCall(
                        name="write_file",
                        args={"path": "greet.py", "content": "def greet(): return 'hello'\n"},
                    )
                ],
                usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
            ),
            LLMResponse(model="neon-test", text="Created greet.py"),
            LLMResponse(model="neon-test", text="Created test_greet.py"),
        ]
    )
    config = AgentConfig(project_root=tmp_path)
    worker = WorkerAgent(config=config, client=client)

    r1 = worker.execute_task(plan.tasks[0], plan, {})
    assert r1.success is True
    assert (tmp_path / "greet.py").exists()

    r2 = worker.execute_task(plan.tasks[1], plan, {"T1": r1.summary})
    assert r2.success is True
    # Second task starts with a fresh 1-message history containing T1's summary.
    assert len(client.seen_messages[2]) == 1
    assert "Created greet.py" in client.seen_messages[2][0].content


def test_worker_populates_fallback_summary_when_model_returns_empty_text(tmp_path: Path) -> None:
    plan = Plan(
        objective="Fix theme",
        tasks=[TaskSpec(id="T1", description="Fix dark theme styles in style.css")],
    )
    client = _ScriptedClient(
        [
            LLMResponse(
                model="qwen3.5-9b",
                tool_calls=[
                    ToolCall(name="write_file", args={"path": "style.css", "content": "body {}\n"})
                ],
            ),
            # Reasoning model finishes in thoughts with empty final text
            LLMResponse(model="qwen3.5-9b", thoughts="All done!", text=""),
        ]
    )
    worker = WorkerAgent(config=AgentConfig(project_root=tmp_path), client=client)

    res = worker.execute_task(plan.tasks[0], plan, {})
    assert res.success is True
    assert "Fix dark theme styles in style.css" in res.summary
    assert "style.css" in res.summary


def test_worker_prompt_includes_shared_contract_and_skills_brief(tmp_path: Path) -> None:
    plan = Plan(
        objective="Build Minesweeper",
        shared_contract=["DOM IDs: #game-board, #theme-toggle", "CSS classes: .cell, .cell.revealed"],
        tasks=[TaskSpec(id="T1", description="Implement board")],
    )
    client = _ScriptedClient([LLMResponse(model="m", text="Done.")])
    worker = WorkerAgent(config=AgentConfig(project_root=tmp_path), client=client)

    worker.execute_task(
        plan.tasks[0],
        plan,
        {},
        skills_brief="# Web App Checklist\n- Wire click handlers.",
    )
    prompt = client.seen_messages[0][0].content
    assert "## Shared Interface Contract" in prompt
    assert "#game-board" in prompt
    assert "## Domain Checklist" in prompt
    assert "Wire click handlers." in prompt
