"""Append-only runtime telemetry logging to .agent/history.jsonl."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agent.llm.base import LLMResponse

AGENT_DIR_IGNORE_ENTRY = ".agent/"


def ensure_agent_dir(project_root: Path) -> Path:
    """Create .agent/ inside project_root and ensure .gitignore excludes it."""
    agent_dir = project_root / ".agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    _ensure_gitignored(project_root)
    return agent_dir


def _ensure_gitignored(project_root: Path) -> None:
    """Add .agent/ to project_root/.gitignore if a .gitignore exists or is created."""
    gitignore = project_root / ".gitignore"
    if gitignore.exists():
        content = gitignore.read_text(encoding="utf-8")
        if any(line.strip() in {".agent", ".agent/"} for line in content.splitlines()):
            return
        prefix = "" if (not content or content.endswith("\n")) else "\n"
        with gitignore.open("a", encoding="utf-8") as fh:
            fh.write(f"{prefix}{AGENT_DIR_IGNORE_ENTRY}\n")
    else:
        gitignore.write_text(f"{AGENT_DIR_IGNORE_ENTRY}\n", encoding="utf-8")


class TelemetryEvent(BaseModel):
    """Structured record appended to .agent/history.jsonl."""

    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    event_type: str
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    prompt_version: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TelemetryLogger:
    """Writes telemetry events as JSONL lines inside .agent/history.jsonl."""

    def __init__(self, project_root: Path) -> None:
        self._project_root = project_root
        self._history_path = project_root / ".agent" / "history.jsonl"

    def log_event(self, event: TelemetryEvent) -> None:
        """Append a single TelemetryEvent line to history.jsonl."""
        ensure_agent_dir(self._project_root)
        with self._history_path.open("a", encoding="utf-8") as fh:
            fh.write(event.model_dump_json() + "\n")

    def log_llm_call(
        self,
        response: LLMResponse,
        *,
        prompt_version: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TelemetryEvent:
        """Record token usage and latency for an LLM call."""
        event = TelemetryEvent(
            event_type="llm_call",
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            total_tokens=response.usage.total_tokens,
            latency_ms=response.latency_ms,
            prompt_version=prompt_version,
            metadata=metadata or {},
        )
        self.log_event(event)
        return event

    def log_tool_call(
        self,
        tool_name: str,
        *,
        is_error: bool,
        latency_ms: float,
        metadata: dict[str, Any] | None = None,
    ) -> TelemetryEvent:
        """Record execution outcome and latency for a tool call."""
        payload = {"tool": tool_name, "is_error": is_error, **(metadata or {})}
        event = TelemetryEvent(
            event_type="tool_call",
            latency_ms=latency_ms,
            metadata=payload,
        )
        self.log_event(event)
        return event
