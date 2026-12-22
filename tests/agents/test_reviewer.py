"""Tests for ReviewerAgent read-only + shell verification and structured verdicts."""

from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from agent.agents.reviewer import ReviewerAgent, format_review_feedback
from agent.config import AgentConfig
from agent.core.schemas import Plan, ReviewIssue, ReviewVerdict, TaskSpec
from agent.llm.base import LLMResponse, Message, StreamCallback, TokenUsage, ToolCall
from agent.tools.registry import ToolSpec
from agent.tools.snapshot import DiffSummary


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

    verdict, usage, _, llm_calls = reviewer.review_task(plan.tasks[0], plan, "Created app.py")

    assert verdict.approved is True
    assert usage.total_tokens == 20
    assert llm_calls == 3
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


def test_reviewer_uses_one_shot_diff_review_when_diff_not_truncated(tmp_path: Path) -> None:
    plan = Plan(objective="Fix bug", tasks=[TaskSpec(id="T1", description="Fix x")])
    approved = ReviewVerdict(approved=True, summary="Diff looks clean.")
    client = _ScriptedClient(
        [LLMResponse(model="neon-test", text=approved.model_dump_json(), parsed=approved)]
    )
    reviewer = ReviewerAgent(config=AgentConfig(project_root=tmp_path), client=client)
    diff = DiffSummary(unified_diff="-x = 1\n+x = 2", changed_files=["a.py"], deleted_files=[])

    verdict, _, _, llm_calls = reviewer.review_task(
        plan.tasks[0], plan, "Fixed x", diff_summary=diff, verify_output="Syntax checks: OK"
    )

    assert verdict.approved is True
    assert llm_calls == 1
    assert client.tool_sets_seen == [[]]


def test_task_review_brief_lists_remaining_tasks_as_out_of_scope(tmp_path: Path) -> None:
    seen_prompts: list[str] = []

    class _CapturingClient(_ScriptedClient):
        def generate(self, messages, **kwargs):
            seen_prompts.append(messages[0].content)
            return super().generate(messages, **kwargs)

    plan = Plan(
        objective="Add styled title",
        acceptance_criteria=["Title exists in HTML", "Title is centered with CSS"],
        tasks=[
            TaskSpec(id="T1", description="Add title element in index.html"),
            TaskSpec(id="T2", description="Add CSS styles in style.css", dependencies=["T1"]),
        ],
    )
    approved = ReviewVerdict(approved=True, summary="T1 HTML looks good.")
    client = _CapturingClient(
        [LLMResponse(model="neon-test", text=approved.model_dump_json(), parsed=approved)]
    )
    reviewer = ReviewerAgent(config=AgentConfig(project_root=tmp_path), client=client)
    diff = DiffSummary(unified_diff="+<h1>Minesweeper</h1>", changed_files=["index.html"], deleted_files=[])

    verdict, _, _, _ = reviewer.review_task(
        plan.tasks[0], plan, "Added title.", diff_summary=diff
    )

    assert verdict.approved is True
    assert "Remaining Plan Tasks" in seen_prompts[0]
    assert "T2" in seen_prompts[0]
    assert "do NOT reject T1 for these" in seen_prompts[0]


def test_truncated_diff_fallback_omits_truncated_diff_from_verdict_prompt(tmp_path: Path) -> None:
    seen_prompts: list[str] = []

    class _CapturingClient(_ScriptedClient):
        def generate(self, messages, **kwargs):
            seen_prompts.append(messages[0].content)
            return super().generate(messages, **kwargs)

    plan = Plan(objective="Fix app", tasks=[TaskSpec(id="T1", description="Fix script.js")])
    approved = ReviewVerdict(approved=True, summary="Verified via full file inspection.")
    client = _CapturingClient(
        [
            LLMResponse(model="m", text="Inspected all files; everything looks good."),
            LLMResponse(model="m", text=approved.model_dump_json(), parsed=approved),
        ]
    )
    reviewer = ReviewerAgent(config=AgentConfig(project_root=tmp_path), client=client)
    trunc_diff = DiffSummary(
        unified_diff="--- a/script.js\n...[truncated 2000 chars]",
        changed_files=["script.js", "style.css"],
        deleted_files=[],
        truncated=True,
    )

    verdict, _, _, llm_calls = reviewer.review_final(
        "Fix app", plan, {"T1": "Done"}, diff_summary=trunc_diff, verify_output="Syntax checks: OK"
    )

    assert verdict.approved is True
    assert llm_calls == 2
    verdict_prompt = seen_prompts[-1]
    assert "## Changed Files\nscript.js, style.css" in verdict_prompt
    assert "## Inspection Findings" in verdict_prompt
    assert "[truncated 2000 chars]" not in verdict_prompt


def test_reviewer_includes_shared_contract_in_review_brief(tmp_path: Path) -> None:
    seen_prompts: list[str] = []

    class _CapturingClient(_ScriptedClient):
        def generate(self, messages, **kwargs):
            seen_prompts.append(messages[0].content)
            return super().generate(messages, **kwargs)

    plan = Plan(
        objective="Build game",
        shared_contract=["DOM IDs: #game-board, #difficulty"],
        tasks=[TaskSpec(id="T1", description="Create index.html")],
    )
    approved = ReviewVerdict(approved=True, summary="Matches contract.")
    client = _CapturingClient(
        [LLMResponse(model="m", text=approved.model_dump_json(), parsed=approved)]
    )
    reviewer = ReviewerAgent(config=AgentConfig(project_root=tmp_path), client=client)
    diff = DiffSummary(unified_diff="+<div id='game-board'></div>", changed_files=["index.html"], deleted_files=[])

    verdict, _, _, _ = reviewer.review_task(plan.tasks[0], plan, "Done", diff_summary=diff)
    assert verdict.approved is True
    assert "## Shared Interface Contract" in seen_prompts[0]
    assert "#game-board" in seen_prompts[0]
