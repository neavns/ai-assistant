"""Runtime configuration, model settings, limits, and timeouts."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

DEFAULT_MODEL = "gemini-2.5-flash"
DEFAULT_LOCAL_BASE_URL = "http://localhost:11434/v1"
ProviderType = Literal["genai", "local"]


class AgentConfig(BaseModel):
    """Explicit runtime configuration passed across agent modules."""

    provider: ProviderType = Field(default="genai", description="LLM backend: genai or local")
    model: str = Field(default=DEFAULT_MODEL, description="Model identifier")
    api_key: str | None = Field(default=None, description="API key (optional for local servers)")
    base_url: str | None = Field(default=None, description="Base URL for local HTTP LLM server")
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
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
        provider: ProviderType | None = None,
        base_url: str | None = None,
    ) -> AgentConfig:
        """Build configuration from environment variables with optional overrides."""
        resolved_root = (project_root or Path.cwd()).expanduser().resolve()
        raw_provider = (provider or os.environ.get("AGENT_PROVIDER") or "genai").strip().lower()
        resolved_provider: ProviderType = "local" if raw_provider == "local" else "genai"
        resolved_model = model or os.environ.get("AGENT_MODEL") or DEFAULT_MODEL
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        resolved_base_url = base_url or os.environ.get("AGENT_BASE_URL")
        if resolved_provider == "local" and not resolved_base_url:
            resolved_base_url = DEFAULT_LOCAL_BASE_URL
        raw_turns = os.environ.get("AGENT_MAX_TOOL_TURNS")
        max_tool_turns = int(raw_turns) if raw_turns and raw_turns.isdigit() else 25
        raw_temp = os.environ.get("AGENT_TEMPERATURE")
        temperature: float | None = None
        if raw_temp is not None:
            try:
                temperature = float(raw_temp)
            except ValueError:
                temperature = None
        elif resolved_provider == "local":
            temperature = 0.6
        return cls(
            provider=resolved_provider,
            model=resolved_model,
            api_key=api_key,
            base_url=resolved_base_url,
            temperature=temperature,
            project_root=resolved_root,
            max_tool_turns=max_tool_turns,
        )
