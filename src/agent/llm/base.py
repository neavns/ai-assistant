"""Minimal LLM client protocol and shared message/tool schemas."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal, Protocol

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from agent.tools.registry import ToolSpec

StreamCallback = Callable[[str], None]


class RepetitionLoopError(RuntimeError):
    """Raised when a local model enters a degenerate thought repetition loop."""


class TokenUsage(BaseModel):
    """Token consumption reported by a single model call."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class ToolCall(BaseModel):
    """Tool invocation requested by the model."""

    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    call_id: str | None = None
    thought_signature: bytes | None = None
    raw_args_error: str | None = None


class ToolResult(BaseModel):
    """Result of executing a model-requested tool call."""

    name: str
    output: str
    is_error: bool = False
    call_id: str | None = None


class Message(BaseModel):
    """Single conversation turn sent to or received from the model."""

    role: Literal["user", "model"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)


class LLMResponse(BaseModel):
    """Normalized response returned by any LLMClient implementation."""

    text: str = ""
    thoughts: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    model: str
    provider: str = ""
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    parsed: Any | None = None


class LLMClient(Protocol):
    """Minimal interface isolating the codebase from a specific model SDK."""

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
        """Generate a model response, optionally streaming thoughts/text and calling tools."""
        ...
