"""Tests for verbatim session transcript logging (.agent/sessions/<id>.jsonl)."""

from pathlib import Path

from agent.llm.base import LLMResponse, TokenUsage, ToolCall
from agent.persistence.transcript import TranscriptLogger


def test_transcript_logger_persists_verbatim_events_and_thoughts(tmp_path: Path) -> None:
    logger = TranscriptLogger(tmp_path, session_id="20261221-190000-abc123")
    logger.log_user_message("Build a calculator")
    logger.log_llm_turn(
        LLMResponse(
            model="test-model",
            text="Writing calc.py",
            thoughts="Step 1: create add and subtract functions carefully.",
            tool_calls=[
                ToolCall(
                    name="write_file",
                    args={"path": "calc.py", "content": "def add(a, b): return a + b\n"},
                    call_id="c1",
                    thought_signature=b"opaque-sig",
                )
            ],
            usage=TokenUsage(input_tokens=100, output_tokens=40, total_tokens=140),
        ),
        role="worker",
        stage="worker:T1",
        turn=1,
        prompt_version="1.0",
    )
    logger.log_tool_result(
        "write_file", "Wrote calc.py", is_error=False, role="worker", stage="worker:T1", turn=1, call_id="c1"
    )
    logger.log_action({"turn": 1, "tool": "write_file", "target": "calc.py"}, role="worker", stage="worker:T1", turn=1)
    logger.log_compaction(
        stage=2, before_tokens=20000, after_tokens=6000, saved_tokens=14000, model="fast-model", role="worker", summary="Summary"
    )
    logger.log_assistant_message("Done building calculator", metadata={"state": "COMPLETED"})

    assert logger.path == tmp_path / ".agent" / "sessions" / "20261221-190000-abc123.jsonl"
    entries = logger.load_entries()
    assert [e.event_type for e in entries] == [
        "user_message",
        "llm_turn",
        "tool_result",
        "action",
        "compaction",
        "assistant_message",
    ]
    llm_entry = entries[1]
    assert llm_entry.thoughts == "Step 1: create add and subtract functions carefully."
    assert llm_entry.tool_calls[0]["name"] == "write_file"
    assert "thought_signature" not in llm_entry.tool_calls[0]
    assert entries[4].metadata["saved_tokens"] == 14000


def test_transcript_logger_switches_session_without_deleting_old_file(tmp_path: Path) -> None:
    logger = TranscriptLogger(tmp_path, session_id="sess-1")
    logger.log_user_message("first session")
    old_path = logger.path

    logger.set_session_id("sess-2")
    logger.log_user_message("second session")

    assert old_path.exists()
    assert logger.path.exists()
    assert old_path != logger.path
    assert "first session" in old_path.read_text(encoding="utf-8")
    assert "second session" in logger.path.read_text(encoding="utf-8")
