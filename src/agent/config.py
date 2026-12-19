"""Runtime configuration, model settings, limits, and timeouts."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field

DEFAULT_MODEL = "gemini-2.5-flash"


class AgentConfig(BaseModel):
    """Explicit runtime configuration passed across agent modules."""

    model: str = Field(default=DEFAULT_MODEL, description="Gemini/Neon API model identifier")
    api_key: str | None = Field(default=None, description="Google GenAI API key")
    project_root: Path = Field(default_factory=Path.cwd, description="Target project directory")
    max_tool_turns: int = Field(default=25, ge=1)
    command_timeout_seconds: int = Field(default=60, ge=1)
    max_output_chars: int = Field(default=12_000, ge=256)
    task_retry_limit: int = Field(default=2, ge=0)
    final_review_retry_limit: int = Field(default=2, ge=0)
    show_thinking: bool = Field(default=True, description="Stream model thoughts to the terminal")

    @property
    def agent_dir(self) -> Path:
        """Directory for persistent agent metadata inside the target project."""
        return self.project_root / ".agent"

    @property
    def history_path(self) -> Path:
        """Append-only JSONL execution and telemetry log."""
        return self.agent_dir / "history.jsonl"

    @classmethod
    def from_env(
        cls,
        *,
        project_root: Path | None = None,
        model: str | None = None,
    ) -> AgentConfig:
        """Build configuration from environment variables with optional overrides."""
        resolved_root = (project_root or Path.cwd()).expanduser().resolve()
        resolved_model = model or os.environ.get("AGENT_MODEL") or DEFAULT_MODEL
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        raw_turns = os.environ.get("AGENT_MAX_TOOL_TURNS")
        max_tool_turns = int(raw_turns) if raw_turns and raw_turns.isdigit() else 25
        return cls(
            model=resolved_model,
            api_key=api_key,
            project_root=resolved_root,
            max_tool_turns=max_tool_turns,
        )
