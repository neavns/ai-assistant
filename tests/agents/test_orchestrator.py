"""Tests for OrchestratorAgent intent triage, planning, clarification, and review loops."""

from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from agent.agents.orchestrator import OrchestratorAgent
from agent.agents.reviewer import ReviewerAgent
from agent.agents.worker import WorkerAgent
from agent.config import AgentConfig
from agent.core.schemas import IntentDecision, Plan, ReviewIssue, ReviewVerdict, TaskSpec
from agent.core.state import WorkflowState
from agent.llm.base import LLMResponse, Message, StreamCallback, TokenUsage, ToolCall
from agent.persistence.store import ProjectStore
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


def _intent(action: str = "proceed", reply: str = "") -> LLMResponse:
    decision = IntentDecision(action=action, reply=reply)
    return LLMResponse(model="neon-test", text=decision.model_dump_json(), parsed=decision)


def test_orchestrator_skips_inspection_when_no_work_needed(tmp_path: Path) -> None:
    client = _ScriptedClient([_intent("cancel", "Got it, stopping here.")])
    config = AgentConfig(project_root=tmp_path)
    orch = OrchestratorAgent(
        config=config, client=client, worker=WorkerAgent(config=config, client=client)
    )

    result = orch.run("no need to do anything else")

    assert result.state == WorkflowState.CANCELLED
    assert result.summary == "Got it, stopping here."
    # Only the single zero-tool intent call ran; no repo inspection or planning.
    assert client.tool_sets_seen == [[]]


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
            _intent("proceed"),
            LLMResponse(
                model="neon-test",
                tool_calls=[ToolCall(name="list_files", args={"directory": "."})],
            ),
            LLMResponse(model="neon-test", text="Empty project directory."),
            LLMResponse(
                model="neon-test",
                text=plan.model_dump_json(),
                parsed=plan,
                usage=TokenUsage(input_tokens=20, output_tokens=10, total_tokens=30),
            ),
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
            LLMResponse(model="neon-test", text="Verified hello.py."),
        ]
    )
    config = AgentConfig(project_root=tmp_path)
    orch = OrchestratorAgent(
        config=config, client=client, worker=WorkerAgent(config=config, client=client)
    )

    result = orch.run("Create a hello script")

    assert result.state == WorkflowState.COMPLETED
    assert len(result.task_results) == 2
    assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "print('hi')\n"
    assert set(client.tool_sets_seen[1]) == {"read_file", "list_files", "search_files"}
    assert "write_file" in client.tool_sets_seen[4]


def test_orchestrator_handles_clarification_without_reinspecting(tmp_path: Path) -> None:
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
            _intent("proceed"),
            LLMResponse(model="neon-test", text="Empty dir."),
            LLMResponse(model="neon-test", text=ambiguous.model_dump_json(), parsed=ambiguous),
            # Clarification answer triaged -> proceeds directly to replanning (no re-inspection)
            _intent("proceed"),
            LLMResponse(model="neon-test", text=resolved.model_dump_json(), parsed=resolved),
            LLMResponse(model="neon-test", text="Created main.py."),
        ]
    )
    config = AgentConfig(project_root=tmp_path)
    orch = OrchestratorAgent(
        config=config, client=client, worker=WorkerAgent(config=config, client=client)
    )

    asked: list[str] = []
    result = orch.run(
        "Build a CLI",
        clarification_provider=lambda q: (asked.append(q), "Python")[1],
    )

    assert asked == ["Python or TypeScript?"]
    assert result.state == WorkflowState.COMPLETED
    assert len(result.task_results) == 1


def test_orchestrator_stops_when_clarification_declines_work(tmp_path: Path) -> None:
    ambiguous = Plan(
        objective="Continue app",
        needs_clarification=True,
        clarification_question="What would you like to add?",
    )
    client = _ScriptedClient(
        [
            _intent("proceed"),
            LLMResponse(model="neon-test", text="App already implemented."),
            LLMResponse(model="neon-test", text=ambiguous.model_dump_json(), parsed=ambiguous),
            _intent("cancel", "Understood, no further changes needed."),
        ]
    )
    config = AgentConfig(project_root=tmp_path)
    orch = OrchestratorAgent(
        config=config, client=client, worker=WorkerAgent(config=config, client=client)
    )

    result = orch.run(
        "continue",
        clarification_provider=lambda _q: "no need to do anything else",
    )

    assert result.state == WorkflowState.CANCELLED
    assert result.summary == "Understood, no further changes needed."
    assert len(client.tool_sets_seen) == 4


def test_orchestrator_reworks_rejected_task_then_approves(tmp_path: Path) -> None:
    plan = Plan(objective="Add greet", tasks=[TaskSpec(id="T1", description="Create greet.py")])
    rejected = ReviewVerdict(
        approved=False,
        issues=[ReviewIssue(severity="high", description="Missing return value")],
        suggested_actions=["Return 'hello'"],
    )
    approved = ReviewVerdict(approved=True, summary="Looks good.")
    client = _ScriptedClient(
        [
            _intent("proceed"),
            LLMResponse(model="neon-test", text="Empty."),
            LLMResponse(model="neon-test", text=plan.model_dump_json(), parsed=plan),
            LLMResponse(model="neon-test", text="Wrote draft greet.py."),
            LLMResponse(model="neon-test", text="Checked greet.py, bug found."),
            LLMResponse(model="neon-test", text=rejected.model_dump_json(), parsed=rejected),
            LLMResponse(model="neon-test", text="Fixed return value."),
            LLMResponse(model="neon-test", text="Checked again, passes."),
            LLMResponse(model="neon-test", text=approved.model_dump_json(), parsed=approved),
            LLMResponse(model="neon-test", text="All criteria met."),
            LLMResponse(model="neon-test", text=approved.model_dump_json(), parsed=approved),
        ]
    )
    config = AgentConfig(project_root=tmp_path, task_retry_limit=2)
    orch = OrchestratorAgent(
        config=config,
        client=client,
        worker=WorkerAgent(config=config, client=client),
        reviewer=ReviewerAgent(config=config, client=client),
    )

    result = orch.run("Add greet")

    assert result.state == WorkflowState.COMPLETED
    assert result.task_results[0].attempts == 2
    assert result.final_review is not None and result.final_review.approved is True


def test_orchestrator_fails_when_task_retry_limit_exhausted(tmp_path: Path) -> None:
    plan = Plan(objective="Fix bug", tasks=[TaskSpec(id="T1", description="Fix it")])
    rejected = ReviewVerdict(approved=False, summary="Still broken.")
    client = _ScriptedClient(
        [
            _intent("proceed"),
            LLMResponse(model="neon-test", text="Empty."),
            LLMResponse(model="neon-test", text=plan.model_dump_json(), parsed=plan),
            LLMResponse(model="neon-test", text="Attempt 1."),
            LLMResponse(model="neon-test", text="Inspect 1."),
            LLMResponse(model="neon-test", text=rejected.model_dump_json(), parsed=rejected),
            LLMResponse(model="neon-test", text="Attempt 2."),
            LLMResponse(model="neon-test", text="Inspect 2."),
            LLMResponse(model="neon-test", text=rejected.model_dump_json(), parsed=rejected),
        ]
    )
    config = AgentConfig(project_root=tmp_path, task_retry_limit=1)
    orch = OrchestratorAgent(
        config=config,
        client=client,
        worker=WorkerAgent(config=config, client=client),
        reviewer=ReviewerAgent(config=config, client=client),
    )

    result = orch.run("Fix bug")

    assert result.state == WorkflowState.FAILED
    assert result.task_results[0].attempts == 2


def test_orchestrator_replans_on_final_review_rejection(tmp_path: Path) -> None:
    initial_plan = Plan(objective="Build app", tasks=[TaskSpec(id="T1", description="Create app")])
    fix_plan = Plan(objective="Fix integration", tasks=[TaskSpec(id="F1", description="Fix wiring")])
    approved = ReviewVerdict(approved=True, summary="Approved.")
    final_reject = ReviewVerdict(
        approved=False,
        issues=[ReviewIssue(severity="high", description="CLI not wired")],
        suggested_actions=["Wire CLI entrypoint"],
    )
    client = _ScriptedClient(
        [
            _intent("proceed"),
            LLMResponse(model="neon-test", text="Empty."),
            LLMResponse(model="neon-test", text=initial_plan.model_dump_json(), parsed=initial_plan),
            LLMResponse(model="neon-test", text="Created app."),
            LLMResponse(model="neon-test", text="T1 ok."),
            LLMResponse(model="neon-test", text=approved.model_dump_json(), parsed=approved),
            LLMResponse(model="neon-test", text="Missing wiring."),
            LLMResponse(model="neon-test", text=final_reject.model_dump_json(), parsed=final_reject),
            LLMResponse(model="neon-test", text=fix_plan.model_dump_json(), parsed=fix_plan),
            LLMResponse(model="neon-test", text="Wired CLI."),
            LLMResponse(model="neon-test", text="F1 ok."),
            LLMResponse(model="neon-test", text=approved.model_dump_json(), parsed=approved),
            LLMResponse(model="neon-test", text="Everything works."),
            LLMResponse(model="neon-test", text=approved.model_dump_json(), parsed=approved),
        ]
    )
    config = AgentConfig(project_root=tmp_path, final_review_retry_limit=1)
    orch = OrchestratorAgent(
        config=config,
        client=client,
        worker=WorkerAgent(config=config, client=client),
        reviewer=ReviewerAgent(config=config, client=client),
    )

    result = orch.run("Build app")

    assert result.state == WorkflowState.COMPLETED
    assert [tr.task_id for tr in result.task_results] == ["T1", "F1"]
    assert result.final_review is not None and result.final_review.approved is True


def test_orchestrator_persists_context_and_loads_it_on_follow_up(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path)
    plan1 = Plan(objective="Build minesweeper", tasks=[TaskSpec(id="T1", description="Create game")])
    plan2 = Plan(objective="Add dark theme", tasks=[TaskSpec(id="T1", description="Update CSS")])
    follow_up_intent = IntentDecision(action="proceed", request_kind="follow_up")
    seen_prompts: list[str] = []

    class _CapturingClient(_ScriptedClient):
        def generate(self, messages, **kwargs):
            seen_prompts.append(messages[0].content)
            return super().generate(messages, **kwargs)

    client = _CapturingClient(
        [
            # Run 1
            _intent("proceed"),
            LLMResponse(model="neon-test", text="Empty."),
            LLMResponse(model="neon-test", text=plan1.model_dump_json(), parsed=plan1),
            LLMResponse(model="neon-test", text="Created minesweeper."),
            # Run 2 (fresh Orchestrator reading persisted .agent/ files)
            LLMResponse(
                model="neon-test",
                text=follow_up_intent.model_dump_json(),
                parsed=follow_up_intent,
            ),
            LLMResponse(model="neon-test", text="Found existing minesweeper."),
            LLMResponse(model="neon-test", text=plan2.model_dump_json(), parsed=plan2),
            LLMResponse(model="neon-test", text="Updated CSS to dark theme."),
        ]
    )
    config = AgentConfig(project_root=tmp_path)
    orch1 = OrchestratorAgent(
        config=config, client=client, worker=WorkerAgent(config=config, client=client), store=store
    )
    r1 = orch1.run("Build minesweeper")
    assert r1.state == WorkflowState.COMPLETED
    assert (tmp_path / ".agent" / "project.json").exists()
    assert (tmp_path / ".agent" / "context.json").exists()

    # Simulate brand-new CLI session with a fresh OrchestratorAgent
    orch2 = OrchestratorAgent(
        config=config, client=client, worker=WorkerAgent(config=config, client=client), store=store
    )
    r2 = orch2.run("Change the design to dark mode")
    assert r2.state == WorkflowState.COMPLETED
    # Follow-up intent prompt received the persisted context from Run 1
    assert "Build minesweeper" in seen_prompts[4]
    assert "Create game" in seen_prompts[4]


def test_orchestrator_repairs_invalid_plan_once(tmp_path: Path) -> None:
    bad_plan = Plan(
        objective="Update app",
        tasks=[TaskSpec(id="T4", description="Edit UI", dependencies=["T1"])],
    )
    fixed_plan = Plan(
        objective="Update app",
        tasks=[TaskSpec(id="T1", description="Edit UI", dependencies=[])],
    )
    client = _ScriptedClient(
        [
            _intent("proceed"),
            LLMResponse(model="neon-test", text="Existing app."),
            LLMResponse(model="neon-test", text=bad_plan.model_dump_json(), parsed=bad_plan),
            LLMResponse(model="neon-test", text=fixed_plan.model_dump_json(), parsed=fixed_plan),
            LLMResponse(model="neon-test", text="Updated UI."),
        ]
    )
    config = AgentConfig(project_root=tmp_path)
    orch = OrchestratorAgent(
        config=config, client=client, worker=WorkerAgent(config=config, client=client)
    )

    result = orch.run("Update UI")

    assert result.state == WorkflowState.COMPLETED
    assert [tr.task_id for tr in result.task_results] == ["T1"]
