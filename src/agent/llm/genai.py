"""Google GenAI SDK client implementation with tool calling and thinking streams."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from google import genai
from google.genai import types
from pydantic import BaseModel

from agent.config import AgentConfig
from agent.llm.base import LLMResponse, Message, StreamCallback, TokenUsage, ToolCall

if TYPE_CHECKING:
    from agent.tools.registry import ToolSpec


def _extract_usage(raw_response: Any) -> TokenUsage:
    """Safely extract token counts from a google-genai response."""
    meta = getattr(raw_response, "usage_metadata", None)
    if meta is None:
        return TokenUsage()
    input_tokens = getattr(meta, "prompt_token_count", None) or 0
    output_tokens = getattr(meta, "candidates_token_count", None) or 0
    total_tokens = getattr(meta, "total_token_count", None) or (
        input_tokens + output_tokens
    )
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )


def _build_contents(messages: Sequence[Message]) -> list[types.Content]:
    """Convert internal Message objects into google-genai Content items."""
    contents: list[types.Content] = []
    for msg in messages:
        parts: list[types.Part] = []
        if msg.content:
            parts.append(types.Part.from_text(text=msg.content))
        for tc in msg.tool_calls:
            fc = types.FunctionCall(name=tc.name, args=tc.args, id=tc.call_id)
            parts.append(types.Part(function_call=fc, thought_signature=tc.thought_signature))
        for tr in msg.tool_results:
            fr = types.FunctionResponse(
                name=tr.name,
                id=tr.call_id,
                response={"result": tr.output, "is_error": tr.is_error},
            )
            parts.append(types.Part(function_response=fr))
        if parts:
            contents.append(types.Content(role=msg.role, parts=parts))
    return contents


def _build_config(
    *,
    system_instruction: str | None,
    response_schema: type[BaseModel] | None,
    tools: Sequence[ToolSpec] | None,
    include_thoughts: bool,
    reasoning_effort: str | None = None,
) -> types.GenerateContentConfig | None:
    """Build GenerateContentConfig for system prompt, tools, thinking, and schema."""
    kwargs: dict[str, Any] = {}
    if system_instruction:
        kwargs["system_instruction"] = system_instruction
    if response_schema is not None:
        kwargs["response_mime_type"] = "application/json"
        kwargs["response_schema"] = response_schema
    elif reasoning_effort == "none":
        kwargs["thinking_config"] = types.ThinkingConfig(
            include_thoughts=False, thinking_budget=0
        )
    elif reasoning_effort is not None:
        kwargs["thinking_config"] = types.ThinkingConfig(
            include_thoughts=include_thoughts,
            thinking_level=reasoning_effort.upper(),  # type: ignore[arg-type]
        )
    elif include_thoughts:
        kwargs["thinking_config"] = types.ThinkingConfig(include_thoughts=True)
    if tools:
        declarations = [
            types.FunctionDeclaration(
                name=spec.name,
                description=spec.description,
                parameters_json_schema=spec.parameters,
            )
            for spec in tools
        ]
        kwargs["tools"] = [types.Tool(function_declarations=declarations)]
    return types.GenerateContentConfig(**kwargs) if kwargs else None


def _collect_parts(
    raw: Any,
    text_chunks: list[str],
    thought_chunks: list[str],
    tool_calls: list[ToolCall],
    *,
    on_thought: StreamCallback | None,
    on_text: StreamCallback | None,
) -> None:
    """Extract thought text, answer text, and tool calls from one response/chunk."""
    candidates = getattr(raw, "candidates", None) or []
    if not candidates:
        fallback_text = getattr(raw, "text", None)
        if fallback_text:
            text_chunks.append(fallback_text)
            if on_text:
                on_text(fallback_text)
        return

    content = getattr(candidates[0], "content", None)
    for part in getattr(content, "parts", None) or []:
        part_text = getattr(part, "text", None)
        if getattr(part, "thought", False) and part_text:
            thought_chunks.append(part_text)
            if on_thought:
                on_thought(part_text)
        elif getattr(part, "function_call", None) is not None:
            fc = part.function_call
            tool_calls.append(
                ToolCall(
                    name=fc.name,
                    args=dict(fc.args or {}),
                    call_id=getattr(fc, "id", None),
                    thought_signature=getattr(part, "thought_signature", None),
                )
            )
        elif part_text:
            text_chunks.append(part_text)
            if on_text:
                on_text(part_text)


class GenAIClient:
    """LLMClient implementation backed by the google-genai SDK."""

    def __init__(self, config: AgentConfig, *, sdk_client: Any | None = None) -> None:
        if sdk_client is None and not config.api_key:
            raise ValueError(
                "Missing API key. Set GEMINI_API_KEY or GOOGLE_API_KEY in your environment."
            )
        self._model = config.model
        self._show_thinking = config.show_thinking
        self._reasoning_effort = config.reasoning_effort
        self._client = sdk_client or genai.Client(api_key=config.api_key)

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
        """Send messages to Google GenAI, streaming thoughts/text when supported."""
        contents = _build_contents(messages)
        gen_config = _build_config(
            system_instruction=system_instruction,
            response_schema=response_schema,
            tools=tools,
            include_thoughts=self._show_thinking,
            reasoning_effort=self._reasoning_effort,
        )
        start = time.perf_counter()
        use_stream = (
            response_schema is None
            and (on_thought is not None or on_text is not None)
            and hasattr(self._client.models, "generate_content_stream")
        )
        if use_stream:
            return self._generate_stream(contents, gen_config, start, on_thought, on_text)
        return self._generate_once(contents, gen_config, response_schema, start, on_thought, on_text)

    def _generate_stream(
        self,
        contents: list[types.Content],
        gen_config: types.GenerateContentConfig | None,
        start: float,
        on_thought: StreamCallback | None,
        on_text: StreamCallback | None,
    ) -> LLMResponse:
        text_chunks: list[str] = []
        thought_chunks: list[str] = []
        tool_calls: list[ToolCall] = []
        usage = TokenUsage()

        stream = self._client.models.generate_content_stream(
            model=self._model, contents=contents, config=gen_config
        )
        for chunk in stream:
            _collect_parts(
                chunk, text_chunks, thought_chunks, tool_calls,
                on_thought=on_thought, on_text=on_text,
            )
            chunk_usage = _extract_usage(chunk)
            if chunk_usage.total_tokens > 0:
                usage = chunk_usage

        return LLMResponse(
            text="".join(text_chunks),
            thoughts="".join(thought_chunks),
            tool_calls=tool_calls,
            model=self._model,
            provider="genai",
            usage=usage,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )

    def _generate_once(
        self,
        contents: list[types.Content],
        gen_config: types.GenerateContentConfig | None,
        response_schema: type[BaseModel] | None,
        start: float,
        on_thought: StreamCallback | None,
        on_text: StreamCallback | None,
    ) -> LLMResponse:
        raw = self._client.models.generate_content(
            model=self._model, contents=contents, config=gen_config
        )
        text_chunks: list[str] = []
        thought_chunks: list[str] = []
        tool_calls: list[ToolCall] = []
        _collect_parts(
            raw, text_chunks, thought_chunks, tool_calls,
            on_thought=on_thought, on_text=on_text,
        )
        parsed = getattr(raw, "parsed", None) if response_schema is not None else None
        return LLMResponse(
            text="".join(text_chunks),
            thoughts="".join(thought_chunks),
            tool_calls=tool_calls,
            model=self._model,
            provider="genai",
            usage=_extract_usage(raw),
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
            parsed=parsed,
        )
