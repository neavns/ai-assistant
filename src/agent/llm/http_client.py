"""Generic HTTP LLM client for local/self-hosted chat-completions servers."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from agent.config import AgentConfig
from agent.llm.base import LLMResponse, Message, StreamCallback, TokenUsage, ToolCall

if TYPE_CHECKING:
    from agent.tools.registry import ToolSpec

DEFAULT_HTTP_TIMEOUT = 180
MAX_CONSECUTIVE_REPEAT_LINES = 4
TransportFn = Callable[[urllib.request.Request, int], Any]


def _resolve_endpoint(base_url: str) -> str:
    """Normalize a server base URL to its /v1/chat/completions endpoint."""
    cleaned = base_url.rstrip("/")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    if cleaned.endswith("/v1"):
        return f"{cleaned}/chat/completions"
    return f"{cleaned}/v1/chat/completions"


def _build_messages(
    messages: Sequence[Message], system_instruction: str | None
) -> list[dict[str, Any]]:
    """Translate internal Message objects into standard chat-completions JSON."""
    payload: list[dict[str, Any]] = []
    if system_instruction:
        payload.append({"role": "system", "content": system_instruction})

    for msg in messages:
        if msg.role == "model":
            entry: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.call_id or f"call_{idx}",
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.args)},
                    }
                    for idx, tc in enumerate(msg.tool_calls)
                ]
            payload.append(entry)
        elif msg.tool_results:
            for idx, tr in enumerate(msg.tool_results):
                payload.append(
                    {
                        "role": "tool",
                        "tool_call_id": tr.call_id or f"call_{idx}",
                        "content": tr.output,
                    }
                )
            if msg.content:
                payload.append({"role": "user", "content": msg.content})
        else:
            payload.append({"role": "user", "content": msg.content})
    return payload


def _build_payload(
    *,
    model: str,
    messages: Sequence[Message],
    system_instruction: str | None,
    response_schema: type[BaseModel] | None,
    tools: Sequence[ToolSpec] | None,
    stream: bool,
    temperature: float | None = None,
) -> dict[str, Any]:
    """Construct the JSON request body for /v1/chat/completions."""
    body: dict[str, Any] = {
        "model": model,
        "messages": _build_messages(messages, system_instruction),
        "stream": stream,
    }
    if temperature is not None:
        body["temperature"] = temperature
        body["frequency_penalty"] = 0.15
    if stream:
        body["stream_options"] = {"include_usage": True}
    if tools:
        body["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in tools
        ]
    if response_schema is not None:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": response_schema.__name__,
                "schema": response_schema.model_json_schema(),
            },
        }
    return body


def _parse_usage(raw_usage: dict[str, Any] | None) -> TokenUsage:
    if not raw_usage:
        return TokenUsage()
    in_tok = int(raw_usage.get("prompt_tokens") or 0)
    out_tok = int(raw_usage.get("completion_tokens") or 0)
    total = int(raw_usage.get("total_tokens") or (in_tok + out_tok))
    return TokenUsage(input_tokens=in_tok, output_tokens=out_tok, total_tokens=total)


def _parse_json_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[-1].strip() == "```":
            stripped = "\n".join(lines[1:-1]).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        return stripped[start : end + 1]
    return stripped


def _is_repeating_thought(thought_chunks: list[str]) -> bool:
    """Detect degenerate verbatim line repetition in streamed reasoning."""
    tail = "".join(thought_chunks[-40:])
    lines = [line.strip() for line in tail.splitlines() if len(line.strip()) >= 20]
    if len(lines) < MAX_CONSECUTIVE_REPEAT_LINES:
        return False
    # Check if the same line appears >= MAX_CONSECUTIVE_REPEAT_LINES times in the recent window
    window = lines[-12:]
    last = window[-1]
    return window.count(last) >= MAX_CONSECUTIVE_REPEAT_LINES


class HTTPLLMClient:
    """LLMClient for local/remote HTTP servers (Ollama, LM Studio, llama.cpp, vLLM)."""

    def __init__(
        self,
        config: AgentConfig,
        *,
        transport: TransportFn | None = None,
        timeout_seconds: int = DEFAULT_HTTP_TIMEOUT,
    ) -> None:
        if not config.base_url:
            raise ValueError(
                "Missing AGENT_BASE_URL for local provider (e.g. http://<host>:11434/v1)."
            )
        self._model = config.model
        self._endpoint = _resolve_endpoint(config.base_url)
        self._api_key = config.api_key
        self._temperature = config.temperature
        self._transport = transport or (lambda req, t: urllib.request.urlopen(req, timeout=t))
        self._timeout = timeout_seconds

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
        """Send chat-completions request over HTTP with optional SSE streaming."""
        use_stream = response_schema is None and (on_thought is not None or on_text is not None)
        body = _build_payload(
            model=self._model,
            messages=messages,
            system_instruction=system_instruction,
            response_schema=response_schema,
            tools=tools,
            stream=use_stream,
            temperature=self._temperature,
        )
        req = self._build_request(body)
        start = time.perf_counter()
        try:
            with self._transport(req, self._timeout) as resp:
                if use_stream:
                    return self._read_stream(resp, start, on_thought, on_text)
                data = json.loads(resp.read().decode("utf-8"))
                return self._parse_response(data, response_schema, start, on_thought, on_text)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()[:300]
            raise RuntimeError(
                f"HTTP {exc.code} from {self._endpoint}: {detail or exc.reason}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"HTTP LLM request to {self._endpoint} failed: {exc}") from exc

    def _build_request(self, body: dict[str, Any]) -> urllib.request.Request:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return urllib.request.Request(
            self._endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )

    def _read_stream(
        self,
        resp: Any,
        start: float,
        on_thought: StreamCallback | None,
        on_text: StreamCallback | None,
    ) -> LLMResponse:
        text_chunks: list[str] = []
        thought_chunks: list[str] = []
        tool_buffers: dict[int, dict[str, str]] = {}
        usage = TokenUsage()

        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("usage"):
                usage = _parse_usage(chunk["usage"])
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if thought:
                thought_chunks.append(thought)
                if on_thought:
                    on_thought(thought)
                if _is_repeating_thought(thought_chunks):
                    raise RuntimeError(
                        "Local model entered a repetition loop while thinking; aborted turn."
                    )
            content = delta.get("content") or ""
            if content:
                text_chunks.append(content)
                if on_text:
                    on_text(content)
            for tc_delta in delta.get("tool_calls") or []:
                idx = int(tc_delta.get("index", 0))
                buf = tool_buffers.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                if tc_delta.get("id"):
                    buf["id"] = tc_delta["id"]
                fn = tc_delta.get("function") or {}
                if fn.get("name"):
                    buf["name"] += fn["name"]
                if fn.get("arguments"):
                    buf["arguments"] += fn["arguments"]

        tool_calls = [
            ToolCall(
                name=buf["name"],
                args=_parse_json_args(buf["arguments"]),
                call_id=buf["id"] or f"call_{idx}",
            )
            for idx, buf in sorted(tool_buffers.items())
            if buf["name"]
        ]
        return LLMResponse(
            text="".join(text_chunks),
            thoughts="".join(thought_chunks),
            tool_calls=tool_calls,
            model=self._model,
            usage=usage,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )

    def _parse_response(
        self,
        data: dict[str, Any],
        response_schema: type[BaseModel] | None,
        start: float,
        on_thought: StreamCallback | None,
        on_text: StreamCallback | None,
    ) -> LLMResponse:
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        text = msg.get("content") or ""
        thoughts = msg.get("reasoning_content") or msg.get("reasoning") or ""
        if thoughts and on_thought:
            on_thought(thoughts)
        if text and on_text:
            on_text(text)

        tool_calls = [
            ToolCall(
                name=(tc.get("function") or {}).get("name", ""),
                args=_parse_json_args((tc.get("function") or {}).get("arguments")),
                call_id=tc.get("id") or f"call_{idx}",
            )
            for idx, tc in enumerate(msg.get("tool_calls") or [])
        ]
        parsed = (
            response_schema.model_validate_json(_strip_json_fences(text))
            if response_schema is not None and text.strip()
            else None
        )
        return LLMResponse(
            text=text,
            thoughts=thoughts,
            tool_calls=tool_calls,
            model=self._model,
            usage=_parse_usage(data.get("usage")),
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
            parsed=parsed,
        )
