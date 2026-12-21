"""Append-only runtime telemetry logging to .agent/history.jsonl."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agent.llm.base import LLMResponse

AGENT_DIR_IGNORE_ENTRY = ".agent/"

# Approximate USD per 1,000,000 tokens: (input_per_1m, output_per_1m).
# Matched by longest prefix so dated/preview variants resolve automatically.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-4-neon": (2.00, 12.00),
    "gemini-3.1-pro": (2.00, 12.00),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3-pro": (2.00, 12.00),
    "gemini-3-flash": (0.50, 3.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.0-flash-lite": (0.075, 0.30),
    "gemini-2.0-flash": (0.10, 0.40),
}


def _env_pricing_override() -> tuple[float, float] | None:
    """Read optional AGENT_INPUT_COST_PER_1M / AGENT_OUTPUT_COST_PER_1M overrides."""
    raw_in = os.environ.get("AGENT_INPUT_COST_PER_1M")
    raw_out = os.environ.get("AGENT_OUTPUT_COST_PER_1M")
    if raw_in is None or raw_out is None:
        return None
    try:
        return float(raw_in), float(raw_out)
    except ValueError:
        return None


def estimate_cost_usd(
    model: str | None,
    input_tokens: int,
    output_tokens: int,
    *,
    provider: str | None = None,
) -> float | None:
    """Estimate USD cost for a model call from token counts, or None if unknown."""
    override = _env_pricing_override()
    if override is not None:
        in_rate, out_rate = override
        return round((input_tokens * in_rate + output_tokens * out_rate) / 1_000_000, 6)

    resolved_provider = (
        provider.strip().lower()
        if provider is not None
        else os.environ.get("AGENT_PROVIDER", "").strip().lower()
    )
    if resolved_provider == "local":
        return 0.0

    if not model:
        return None
    normalized = model.lower().removeprefix("models/")
    best_match: tuple[int, tuple[float, float]] | None = None
    for prefix, rates in MODEL_PRICING_PER_1M.items():
        if normalized.startswith(prefix):
            if best_match is None or len(prefix) > best_match[0]:
                best_match = (len(prefix), rates)
    if best_match is None:
        return None
    in_rate, out_rate = best_match[1]
    cost = (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000
    return round(cost, 6)


def add_costs(a: float | None, b: float | None) -> float | None:
    """Sum two optional USD cost estimates without losing None when both are unknown."""
    if a is None and b is None:
        return None
    return round((a or 0.0) + (b or 0.0), 6)


def format_cost(cost_usd: float | None) -> str:
    """Format an estimated USD cost compactly for terminal display."""
    if cost_usd is None:
        return "~$?"
    return f"~${cost_usd:.4f}"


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
    estimated_cost_usd: float | None = None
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
            estimated_cost_usd=estimate_cost_usd(
                response.model,
                response.usage.input_tokens,
                response.usage.output_tokens,
                provider=response.provider or None,
            ),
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

    def log_compaction(
        self,
        *,
        stage: int,
        before_tokens: int,
        after_tokens: int,
        saved_tokens: int,
        context_window: int,
        model: str | None = None,
        latency_ms: float = 0.0,
        role: str = "",
    ) -> TelemetryEvent:
        """Record a context compaction event and its token savings in history.jsonl."""
        event = TelemetryEvent(
            event_type="compaction",
            model=model,
            latency_ms=latency_ms,
            metadata={
                "stage": stage,
                "role": role,
                "before_tokens": before_tokens,
                "after_tokens": after_tokens,
                "saved_tokens": saved_tokens,
                "context_window": context_window,
            },
        )
        self.log_event(event)
        return event
