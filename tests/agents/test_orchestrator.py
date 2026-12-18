"""Tests for OrchestratorAgent planning, clarification, and sequential delegation."""

from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from agent.agents.orchestrator import OrchestratorAgent
from agent.agents.worker import WorkerAgent
from agent.config import AgentConfig
from agent.core.schemas import Plan, TaskSpec
from agent.core.state import WorkflowState
from agent.llm.base import LLMResponse, Message, StreamCallback, TokenUsage, ToolCall
from agent.tools.registry import ToolSpec


class _ScriptedClient:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.tool_sets_seen: list[list[str]] = []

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
        self.tool_sets_seen.append([t.name for t in (tools or [])])
        return self._responses.pop(0)


def test_orchestrator_inspects_read_only_plans_and_delegates(tmp_path: Path) -> None:
    plan = Plan(
        objective="Create hello script",
        acceptance_criteria=["hello.py prints hi"],
        tasks=[
            TaskSpec(id="T1", description="Create hello.py"),
            TaskSpec(id="T2", description="Verify hello.py", dependencies=["T1"]),
        ],
    )
    client = _ScriptedClient(
        [
            # 1. Orchestrator inspection (read-only)
            LLMResponse(
                model="neon-test",
                tool_calls=[ToolCall(name="list_files", args={"directory": "."})],
            ),
            LLMResponse(model="neon-test", text="Empty project directory."),
            # 2. Orchestrator structured planning
            LLMResponse(
                model="neon-test",
                text=plan.model_dump_json(),
                parsed=plan,
                usage=TokenUsage(input_tokens=20, output_tokens=10, total_tokens=30),
            ),
            # 3. Worker T1 writes file
            LLMResponse(
                model="neon-test",
                tool_calls=[
                    ToolCall(
                        name="write_file",
                        args={"path": "hello.py", "content": "print('hi')\n"},
                    )
                ],
            ),
            LLMResponse(model="neon-test", text="Wrote hello.py."),
            # 4. Worker T2 finishes
            LLMResponse(model="neon-test", text="Verified hello.py."),
        ]
    )
    config = AgentConfig(project_root=tmp_path)
    worker = WorkerAgent(config=config, client=client)
    orchestrator = OrchestratorAgent(config=config, client=client, worker=worker)

    result = orchestrator.run("Create a hello script")

    assert result.state == WorkflowState.COMPLETED
    assert len(result.task_results) == 2
    assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "print('hi')\n"
    # Verify Orchestrator inspection only had read-only tools.
    assert set(client.tool_sets_seen[0]) == {"read_file", "list_files", "search_files"}
    assert "write_file" in client.tool_sets_seen[3]


def test_orchestrator_handles_clarification_loop(tmp_path: Path) -> None:
    ambiguous = Plan(
        objective="Clarify stack",
        needs_clarification=True,
        clarification_question="Python or TypeScript?",
    )
    resolved = Plan(
        objective="Create Python CLI",
        tasks=[TaskSpec(id="T1", description="Create main.py")],
    )
    client = _ScriptedClient(
        [
            LLMResponse(model="neon-test", text="Empty dir."),
            LLMResponse(model="neon-test", text=ambiguous.model_dump_json(), parsed=ambiguous),
            LLMResponse(model="neon-test", text="Empty dir."),
            LLMResponse(model="neon-test", text=resolved.model_dump_json(), parsed=resolved),
            LLMResponse(model="neon-test", text="Created main.py."),
        ]
    )
    config = AgentConfig(project_root=tmp_path)
    worker = WorkerAgent(config=config, client=client)
    orchestrator = OrchestratorAgent(config=config, client=client, worker=worker)

    asked: list[str] = []
    result = orchestrator.run(
        "Build a CLI",
        clarification_provider=lambda q: (asked.append(q), "Python")[1],
    )

    assert asked == ["Python or TypeScript?"]
    assert result.state == WorkflowState.COMPLETED
    assert len(result.task_results) == 1
