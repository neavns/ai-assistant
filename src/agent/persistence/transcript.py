"""Append-only verbatim session transcript logging to .agent/sessions/<id>.jsonl."""

from __future__ import annotations

import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from agent.llm.base import LLMResponse, ToolCall
from agent.persistence.telemetry import ensure_agent_dir

TranscriptEventType = Literal[
    "user_message",
    "assistant_message",
    "llm_turn",
    "tool_result",
    "action",
    "compaction",
]


def new_session_id() -> str:
    """Generate a sortable, collision-resistant UTC session identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{secrets.token_hex(3)}"


def _serialize_tool_calls(tool_calls: list[ToolCall]) -> list[dict[str, Any]]:
    """Convert ToolCall objects to JSON-safe dicts without binary thought_signature."""
    return [
        {
            "name": tc.name,
            "args": tc.args,
            "call_id": tc.call_id,
            **({"raw_args_error": tc.raw_args_error} if tc.raw_args_error else {}),
        }
        for tc in tool_calls
    ]


class TranscriptEntry(BaseModel):
    """Single immutable verbatim record appended to .agent/sessions/<id>.jsonl."""

    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    session_id: str
    event_type: TranscriptEventType
    role: str = ""
    stage: str = ""
    turn: int | None = None
    model: str | None = None
    prompt_version: str | None = None
    content: str = ""
    thoughts: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    tool_name: str | None = None
    is_error: bool | None = None
    usage: dict[str, int] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TranscriptLogger:
    """Writes verbatim messages, thoughts, tool results, actions, and compactions."""

    def __init__(self, project_root: Path, session_id: str | None = None) -> None:
        self._project_root = project_root.resolve()
        self._session_id = session_id or new_session_id()

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def path(self) -> Path:
        return self._project_root / ".agent" / "sessions" / f"{self._session_id}.jsonl"

    def set_session_id(self, session_id: str) -> None:
        """Switch to a new active session ID while keeping prior logs intact."""
        self._session_id = session_id

    def log_entry(self, entry: TranscriptEntry) -> None:
        """Append a single TranscriptEntry line to the active session JSONL file."""
        agent_dir = ensure_agent_dir(self._project_root)
        sessions_dir = agent_dir / "sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(entry.model_dump_json() + "\n")

    def log_user_message(self, content: str, *, stage: str = "session") -> None:
        """Record a verbatim user message or clarification answer."""
        self.log_entry(
            TranscriptEntry(
                session_id=self._session_id,
                event_type="user_message",
                role="user",
                stage=stage,
                content=content,
            )
        )

    def log_assistant_message(
        self,
        content: str,
        *,
        stage: str = "session",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Record a final assistant/workflow response shown to the user."""
        self.log_entry(
            TranscriptEntry(
                session_id=self._session_id,
                event_type="assistant_message",
                role="assistant",
                stage=stage,
                content=content,
                metadata=metadata or {},
            )
        )

    def log_llm_turn(
        self,
        response: LLMResponse,
        *,
        role: str,
        stage: str = "",
        turn: int | None = None,
        prompt_version: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Record an LLM turn including verbatim thoughts (stored on disk only)."""
        self.log_entry(
            TranscriptEntry(
                session_id=self._session_id,
                event_type="llm_turn",
                role=role,
                stage=stage,
                turn=turn,
                model=response.model,
                prompt_version=prompt_version,
                content=response.text,
                thoughts=response.thoughts,
                tool_calls=_serialize_tool_calls(response.tool_calls),
                usage=response.usage.model_dump(),
                metadata=metadata or {},
            )
        )

    def log_tool_result(
        self,
        name: str,
        output: str,
        *,
        is_error: bool,
        role: str = "",
        stage: str = "",
        turn: int | None = None,
        call_id: str | None = None,
    ) -> None:
        """Record a verbatim tool result returned to the model."""
        self.log_entry(
            TranscriptEntry(
                session_id=self._session_id,
                event_type="tool_result",
                role=role,
                stage=stage,
                turn=turn,
                tool_name=name,
                content=output,
                is_error=is_error,
                metadata={"call_id": call_id} if call_id else {},
            )
        )

    def log_action(
        self,
        action: dict[str, Any],
        *,
        role: str = "",
        stage: str = "",
        turn: int | None = None,
    ) -> None:
        """Record a structured ActionLedger entry for loop/oscillation analysis."""
        self.log_entry(
            TranscriptEntry(
                session_id=self._session_id,
                event_type="action",
                role=role,
                stage=stage,
                turn=turn,
                tool_name=str(action.get("tool") or "") or None,
                metadata=action,
            )
        )

    def log_compaction(
        self,
        *,
        stage: int,
        before_tokens: int,
        after_tokens: int,
        saved_tokens: int,
        model: str | None = None,
        role: str = "",
        summary: str = "",
    ) -> None:
        """Record a context compaction event and its checkpoint summary."""
        self.log_entry(
            TranscriptEntry(
                session_id=self._session_id,
                event_type="compaction",
                role=role,
                stage=f"stage_{stage}",
                model=model,
                content=summary,
                metadata={
                    "compaction_stage": stage,
                    "before_tokens": before_tokens,
                    "after_tokens": after_tokens,
                    "saved_tokens": saved_tokens,
                },
            )
        )

    def load_entries(self) -> list[TranscriptEntry]:
        """Read all transcript entries for offline analysis or testing."""
        if not self.path.exists():
            return []
        entries: list[TranscriptEntry] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entries.append(TranscriptEntry.model_validate_json(line))
        return entries
