"""Tests for ReviewerAgent read-only + shell verification and structured verdicts."""

from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from agent.agents.reviewer import ReviewerAgent, format_review_feedback
from agent.config import AgentConfig
from agent.core.schemas import Plan, ReviewIssue, ReviewVerdict, TaskSpec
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


def test_reviewer_uses_read_only_plus_shell_and_returns_verdict(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("print('ok')\n", encoding="utf-8")
    plan = Plan(
        objective="Create app",
        acceptance_criteria=["app.py runs cleanly"],
        tasks=[TaskSpec(id="T1", description="Create app.py")],
    )
    approved = ReviewVerdict(approved=True, summary="All checks pass.")
    client = _ScriptedClient(
        [
            LLMResponse(
                model="neon-test",
                tool_calls=[ToolCall(name="read_file", args={"path": "app.py"})],
            ),
            LLMResponse(model="neon-test", text="app.py looks valid."),
            LLMResponse(
                model="neon-test",
                text=approved.model_dump_json(),
                parsed=approved,
                usage=TokenUsage(input_tokens=15, output_tokens=5, total_tokens=20),
            ),
        ]
    )
    reviewer = ReviewerAgent(config=AgentConfig(project_root=tmp_path), client=client)

    verdict, usage, _ = reviewer.review_task(plan.tasks[0], plan, "Created app.py")

    assert verdict.approved is True
    assert usage.total_tokens == 20
    assert set(client.tool_sets_seen[0]) == {
        "read_file",
        "list_files",
        "search_files",
        "execute_command",
    }


def test_format_review_feedback_includes_issues_and_actions() -> None:
    verdict = ReviewVerdict(
        approved=False,
        summary="Persistence missing.",
        issues=[ReviewIssue(severity="high", description="State lost on reload.")],
        suggested_actions=["Save tasks to localStorage."],
    )
    text = format_review_feedback(verdict)
    assert "[high] State lost on reload." in text
    assert "Save tasks to localStorage." in text
