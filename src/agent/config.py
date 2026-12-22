"""Runtime configuration, model settings, limits, and timeouts."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

DEFAULT_MODEL = "gemini-2.5-flash"
DEFAULT_LOCAL_BASE_URL = "http://localhost:11434/v1"
DEFAULT_LOCAL_CONTEXT_WINDOW = 128_000
DEFAULT_CLOUD_CONTEXT_WINDOW = 128_000
DEFAULT_MAX_ACTIVE_CONTEXT_TOKENS = 100_000
DEFAULT_MAX_THOUGHT_CHARS = 12_000
ProviderType = Literal["genai", "local"]
AgentRole = Literal["orchestrator", "worker", "reviewer", "compaction"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high"]
_VALID_REASONING_EFFORTS = {"none", "minimal", "low", "medium", "high"}

MODEL_CONTEXT_WINDOWS: dict[str, int] = {
    "gemini-4-": 1_000_000,
    "gemini-3": 1_000_000,
    "gemini-2.5-": 1_000_000,
    "gemini-2.0-": 1_000_000,
}


def resolve_context_window(model: str, provider: ProviderType, override: int | None = None) -> int:
  """Return configured or conservative default context window (tokens) for a model."""
  if override is not None:
    return override
  if provider == "local":
    return DEFAULT_LOCAL_CONTEXT_WINDOW
  normalized = model.lower().removeprefix("models/")
  for prefix, window in MODEL_CONTEXT_WINDOWS.items():
    if normalized.startswith(prefix):
      return window
  return DEFAULT_CLOUD_CONTEXT_WINDOW


class RoleModelConfig(BaseModel):
  """Optional per-role model and provider override."""

  provider: ProviderType
  model: str
  base_url: str | None = None
  temperature: float | None = Field(default=None, ge=0.0, le=2.0)
  max_tokens: int | None = Field(default=None, ge=64)
  context_window: int | None = Field(default=None, ge=1024)
  reasoning_effort: ReasoningEffort | None = None


class AgentConfig(BaseModel):
  """Explicit runtime configuration passed across agent modules."""

  provider: ProviderType = Field(default="genai", description="LLM backend: genai or local")
  model: str = Field(default=DEFAULT_MODEL, description="Model identifier")
  api_key: str | None = Field(default=None, description="API key (optional for local servers)")
  base_url: str | None = Field(default=None, description="Base URL for local HTTP LLM server")
  temperature: float | None = Field(default=None, ge=0.0, le=2.0)
  frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
  max_tokens: int | None = Field(default=None, ge=64)
  reasoning_effort: ReasoningEffort | None = None
  max_thought_chars: int = Field(default=DEFAULT_MAX_THOUGHT_CHARS, ge=500)
  context_window: int | None = Field(default=None, ge=1024)
  micro_prune_threshold: float = Field(default=0.60, ge=0.3, le=0.9)
  compaction_threshold: float = Field(default=0.75, ge=0.4, le=0.95)
  max_active_context_tokens: int = Field(default=DEFAULT_MAX_ACTIVE_CONTEXT_TOKENS, ge=2048)
  project_root: Path = Field(default_factory=Path.cwd, description="Target project directory")
  max_tool_turns: int = Field(default=25, ge=1)
  command_timeout_seconds: int = Field(default=60, ge=1)
  max_output_chars: int = Field(default=12_000, ge=256)
  task_retry_limit: int = Field(default=2, ge=0)
  final_review_retry_limit: int = Field(default=2, ge=0)
  show_thinking: bool = Field(default=True, description="Stream model thoughts to the terminal")
  orchestrator_model: RoleModelConfig | None = None
  worker_model: RoleModelConfig | None = None
  reviewer_model: RoleModelConfig | None = None
  compaction_model: RoleModelConfig | None = None

  @property
  def raw_context_window(self) -> int:
    """Full configured or inferred context window for this config's model."""
    return resolve_context_window(self.model, self.provider, self.context_window)

  @property
  def effective_context_window(self) -> int:
    """Active working context ceiling capped to avoid cloud-model context rot."""
    return min(self.raw_context_window, self.max_active_context_tokens)

  def for_role(self, role: AgentRole) -> AgentConfig:
    """Return an AgentConfig with any per-role model/provider overrides applied."""
    override = getattr(self, f"{role}_model", None)
    if override is None:
      return self
    return self.model_copy(
        update={
            "provider": override.provider,
            "model": override.model,
            "base_url": override.base_url if override.base_url is not None else self.base_url,
            "temperature": (override.temperature if override.temperature is not None else self.temperature),
            "max_tokens": (override.max_tokens if override.max_tokens is not None else self.max_tokens),
            "context_window": (override.context_window if override.context_window is not None else self.context_window),
            "reasoning_effort": (
                override.reasoning_effort if override.reasoning_effort is not None else self.reasoning_effort
            ),
        })

  def role_model_summary(self) -> dict[str, str]:
    """Return a mapping of role -> 'provider:model' for telemetry and eval reports."""
    summary: dict[str, str] = {}
    for role in ("orchestrator", "worker", "reviewer"):
      rc = self.for_role(role)  # type: ignore[arg-type]
      summary[role] = f"{rc.provider}:{rc.model}"
    return summary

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
    raw_max_tokens = os.environ.get("AGENT_MAX_TOKENS")
    max_tokens = int(raw_max_tokens) if raw_max_tokens and raw_max_tokens.isdigit() else None
    frequency_penalty = _parse_optional_float(os.environ.get("AGENT_FREQUENCY_PENALTY"))
    reasoning_effort = _parse_reasoning_effort(os.environ.get("AGENT_REASONING_EFFORT"))
    raw_thought_chars = os.environ.get("AGENT_MAX_THOUGHT_CHARS")
    max_thought_chars = (
        int(raw_thought_chars)
        if raw_thought_chars and raw_thought_chars.isdigit()
        else DEFAULT_MAX_THOUGHT_CHARS
    )
    raw_ctx = os.environ.get("AGENT_CONTEXT_WINDOW")
    context_window = int(raw_ctx) if raw_ctx and raw_ctx.isdigit() else None
    raw_active = os.environ.get("AGENT_MAX_ACTIVE_CONTEXT_TOKENS")
    max_active_ctx = (int(raw_active) if raw_active and raw_active.isdigit() else DEFAULT_MAX_ACTIVE_CONTEXT_TOKENS)
    raw_thresh = os.environ.get("AGENT_COMPACTION_THRESHOLD")
    compaction_threshold = 0.75
    if raw_thresh is not None:
      try:
        compaction_threshold = float(raw_thresh)
      except ValueError:
        pass
    orch_override = _role_override_from_env(
        "ORCHESTRATOR",
        default_provider=resolved_provider,
        default_model=resolved_model,
        default_base_url=resolved_base_url,
        default_temperature=temperature,
        default_max_tokens=max_tokens,
        default_context_window=context_window,
        default_reasoning_effort=reasoning_effort,
    )
    worker_override = _role_override_from_env(
        "WORKER",
        default_provider=resolved_provider,
        default_model=resolved_model,
        default_base_url=resolved_base_url,
        default_temperature=temperature,
        default_max_tokens=max_tokens,
        default_context_window=context_window,
        default_reasoning_effort=reasoning_effort,
    )
    reviewer_override = _role_override_from_env(
        "REVIEWER",
        default_provider=resolved_provider,
        default_model=resolved_model,
        default_base_url=resolved_base_url,
        default_temperature=temperature,
        default_max_tokens=max_tokens,
        default_context_window=context_window,
        default_reasoning_effort=reasoning_effort,
    )
    compaction_override = _role_override_from_env(
        "COMPACTION",
        default_provider=resolved_provider,
        default_model=resolved_model,
        default_base_url=resolved_base_url,
        default_temperature=temperature,
        default_max_tokens=max_tokens,
        default_context_window=context_window,
        default_reasoning_effort=reasoning_effort,
    )
    return cls(
        provider=resolved_provider,
        model=resolved_model,
        api_key=api_key,
        base_url=resolved_base_url,
        temperature=temperature,
        frequency_penalty=frequency_penalty,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        max_thought_chars=max_thought_chars,
        context_window=context_window,
        compaction_threshold=compaction_threshold,
        max_active_context_tokens=max_active_ctx,
        project_root=resolved_root,
        max_tool_turns=max_tool_turns,
        orchestrator_model=orch_override,
        worker_model=worker_override,
        reviewer_model=reviewer_override,
        compaction_model=compaction_override,
    )


def _parse_optional_float(raw: str | None) -> float | None:
  if raw is None or not raw.strip():
    return None
  try:
    return float(raw.strip())
  except ValueError:
    return None


def _parse_reasoning_effort(raw: str | None) -> ReasoningEffort | None:
  if raw is None:
    return None
  cleaned = raw.strip().lower()
  if cleaned in _VALID_REASONING_EFFORTS:
    return cleaned  # type: ignore[return-value]
  return None


def _role_override_from_env(
    role_prefix: str,
    *,
    default_provider: ProviderType,
    default_model: str,
    default_base_url: str | None,
    default_temperature: float | None,
    default_max_tokens: int | None,
    default_context_window: int | None = None,
    default_reasoning_effort: ReasoningEffort | None = None,
) -> RoleModelConfig | None:
  """Parse AGENT_<ROLE>_{PROVIDER,MODEL,BASE_URL,TEMPERATURE,MAX_TOKENS,CONTEXT_WINDOW,REASONING_EFFORT}."""
  raw_provider = os.environ.get(f"AGENT_{role_prefix}_PROVIDER")
  raw_model = os.environ.get(f"AGENT_{role_prefix}_MODEL")
  raw_base_url = os.environ.get(f"AGENT_{role_prefix}_BASE_URL")
  raw_temp = os.environ.get(f"AGENT_{role_prefix}_TEMPERATURE")
  raw_max_tok = os.environ.get(f"AGENT_{role_prefix}_MAX_TOKENS")
  raw_ctx = os.environ.get(f"AGENT_{role_prefix}_CONTEXT_WINDOW")
  raw_effort = os.environ.get(f"AGENT_{role_prefix}_REASONING_EFFORT")
  if not any((raw_provider, raw_model, raw_base_url, raw_temp, raw_max_tok, raw_ctx, raw_effort)):
    return None

  provider: ProviderType = ("local" if (raw_provider or default_provider).strip().lower() == "local" else "genai")
  model = (raw_model or default_model).strip()
  base_url = raw_base_url or default_base_url
  if provider == "local" and not base_url:
    base_url = DEFAULT_LOCAL_BASE_URL
  temperature = default_temperature
  if raw_temp is not None:
    try:
      temperature = float(raw_temp)
    except ValueError:
      pass
  max_tokens = (int(raw_max_tok) if raw_max_tok and raw_max_tok.isdigit() else default_max_tokens)
  context_window = (int(raw_ctx) if raw_ctx and raw_ctx.isdigit() else default_context_window)
  reasoning_effort = _parse_reasoning_effort(raw_effort) or default_reasoning_effort
  return RoleModelConfig(
      provider=provider,
      model=model,
      base_url=base_url,
      temperature=temperature,
      max_tokens=max_tokens,
      context_window=context_window,
      reasoning_effort=reasoning_effort,
  )
