"""Offline tests for generic HTTPLLMClient."""

from __future__ import annotations

import io
import json
import urllib.request
from typing import Any

import pytest
from pydantic import BaseModel

from agent.config import AgentConfig
from agent.llm.base import Message, ToolCall, ToolResult
from agent.llm.http_client import HTTPLLMClient, _resolve_endpoint
from agent.tools.registry import ToolSpec


class _SamplePlan(BaseModel):
    objective: str


class _FakeHTTPResponse(io.BytesIO):
    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def test_resolve_endpoint_normalizes_urls() -> None:
    assert _resolve_endpoint("http://192.168.1.50:11434") == (
        "http://192.168.1.50:11434/v1/chat/completions"
    )
    assert _resolve_endpoint("http://192.168.1.50:11434/v1/") == (
        "http://192.168.1.50:11434/v1/chat/completions"
    )
    assert _resolve_endpoint("http://192.168.1.50:11434/v1/chat/completions") == (
        "http://192.168.1.50:11434/v1/chat/completions"
    )


def test_http_client_requires_base_url() -> None:
    with pytest.raises(ValueError, match="AGENT_BASE_URL"):
        HTTPLLMClient(AgentConfig(provider="local", base_url=None))


def test_http_client_structured_output_and_message_translation() -> None:
    captured: list[dict[str, Any]] = []

    def fake_transport(req: urllib.request.Request, timeout: int) -> _FakeHTTPResponse:
        assert req.full_url == "http://10.0.0.5:11434/v1/chat/completions"
        assert req.data is not None
        captured.append(json.loads(req.data.decode("utf-8")))
        payload = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": '```json\n{"objective": "Build demo"}\n```',
                    }
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        }
        return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))

    cfg = AgentConfig(provider="local", model="gemma4:e4b", base_url="http://10.0.0.5:11434")
    client = HTTPLLMClient(cfg, transport=fake_transport)
    resp = client.generate(
        [
            Message(role="user", content="Plan this"),
            Message(
                role="model",
                tool_calls=[ToolCall(name="list_files", args={"directory": "."}, call_id="c1")],
            ),
            Message(
                role="user",
                tool_results=[ToolResult(name="list_files", output="app.py", call_id="c1")],
            ),
        ],
        system_instruction="Be concise.",
        response_schema=_SamplePlan,
    )

    assert resp.parsed == _SamplePlan(objective="Build demo")
    assert resp.usage.total_tokens == 30
    assert captured[0]["response_format"]["type"] == "json_schema"
    assert captured[0]["messages"][0]["role"] == "system"
    assert captured[0]["messages"][3]["role"] == "tool"


def test_http_client_streams_thoughts_and_tool_calls() -> None:
    sse_lines = [
        'data: {"choices":[{"delta":{"reasoning_content":"Checking files."}}]}\n',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"tc1","function":{"name":"write_file","arguments":"{\\"path\\":\\"a.py\\","}}]}}]}\n',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"content\\":\\"x=1\\"}"}}]}}]}\n',
        'data: {"choices":[],"usage":{"prompt_tokens":15,"completion_tokens":8,"total_tokens":23}}\n',
        "data: [DONE]\n",
    ]
    raw_bytes = "".join(sse_lines).encode("utf-8")

    def fake_transport(req: urllib.request.Request, timeout: int) -> _FakeHTTPResponse:
        return _FakeHTTPResponse(raw_bytes)

    cfg = AgentConfig(provider="local", model="gemma4:e4b", base_url="http://10.0.0.5:11434/v1")
    client = HTTPLLMClient(cfg, transport=fake_transport)
    thoughts: list[str] = []
    tool = ToolSpec(
        name="write_file",
        description="Write a file",
        parameters={"type": "object", "properties": {}},
        handler=lambda **_: "ok",
    )

    resp = client.generate(
        [Message(role="user", content="Write a.py")],
        tools=[tool],
        on_thought=thoughts.append,
    )

    assert thoughts == ["Checking files."]
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "write_file"
    assert resp.tool_calls[0].args == {"path": "a.py", "content": "x=1"}
    assert resp.usage.total_tokens == 23


def test_http_client_aborts_on_thought_repetition_loop() -> None:
    repeated = "Wait, I am looking at the history right now.\n"
    sse_lines = [
        f'data: {{"choices":[{{"delta":{{"reasoning_content":{json.dumps(repeated)}}}}}]}}\n'
        for _ in range(5)
    ]
    raw_bytes = "".join(sse_lines).encode("utf-8")

    cfg = AgentConfig(provider="local", model="gemma4:12b", base_url="http://10.0.0.5:11434/v1")
    client = HTTPLLMClient(cfg, transport=lambda _req, _t: _FakeHTTPResponse(raw_bytes))

    with pytest.raises(RuntimeError, match="repetition loop"):
        client.generate([Message(role="user", content="Fix bug")], on_thought=lambda _: None)


def test_http_client_surfaces_malformed_tool_args_and_sends_max_tokens() -> None:
    captured: list[dict[str, Any]] = []

    def fake_transport(req: urllib.request.Request, timeout: int) -> _FakeHTTPResponse:
        assert req.data is not None
        captured.append(json.loads(req.data.decode("utf-8")))
        payload = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc1",
                                "type": "function",
                                "function": {"name": "edit_file", "arguments": "{bad json"},
                            }
                        ],
                    }
                }
            ]
        }
        return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))

    cfg = AgentConfig(
        provider="local", model="qwen", base_url="http://10.0.0.5:11434/v1", max_tokens=1024
    )
    client = HTTPLLMClient(cfg, transport=fake_transport)
    resp = client.generate([Message(role="user", content="Edit")])

    assert captured[0]["max_tokens"] == 1024
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].raw_args_error is not None
    assert "Malformed JSON arguments" in resp.tool_calls[0].raw_args_error


def test_http_client_streams_structured_output_with_default_max_tokens() -> None:
    captured: list[dict[str, Any]] = []
    sse_lines = [
        'data: {"choices":[{"delta":{"reasoning_content":"Reviewing diff."}}]}\n',
        'data: {"choices":[{"delta":{"content":"{\\"objective\\": \\"Ship it\\"}"}}]}\n',
        'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}\n',
        "data: [DONE]\n",
    ]
    raw_bytes = "".join(sse_lines).encode("utf-8")

    def fake_transport(req: urllib.request.Request, timeout: int) -> _FakeHTTPResponse:
        assert req.data is not None
        captured.append(json.loads(req.data.decode("utf-8")))
        return _FakeHTTPResponse(raw_bytes)

    cfg = AgentConfig(provider="local", model="qwen", base_url="http://10.0.0.5:11434/v1")
    client = HTTPLLMClient(cfg, transport=fake_transport)
    thoughts: list[str] = []
    resp = client.generate(
        [Message(role="user", content="Review")],
        response_schema=_SamplePlan,
        on_thought=thoughts.append,
    )

    assert captured[0]["stream"] is True
    assert captured[0]["max_tokens"] == 2048
    assert thoughts == ["Reviewing diff."]
    assert resp.parsed == _SamplePlan(objective="Ship it")


def test_http_client_aborts_on_runaway_paraphrased_thought_length() -> None:
    from agent.llm.base import RepetitionLoopError
    from agent.llm.http_client import MAX_THOUGHT_CHARS

    # Distinct non-repeating sentences that exceed MAX_THOUGHT_CHARS
    sse_lines = [
        f'data: {{"choices":[{{"delta":{{"reasoning_content":"Thought step {i}: checking file state carefully. "}}}}]}}\n'
        for i in range(MAX_THOUGHT_CHARS // 30 + 5)
    ]
    raw_bytes = "".join(sse_lines).encode("utf-8")
    cfg = AgentConfig(provider="local", model="qwen", base_url="http://10.0.0.5:11434/v1")
    client = HTTPLLMClient(cfg, transport=lambda _req, _t: _FakeHTTPResponse(raw_bytes))

    with pytest.raises(RepetitionLoopError):
        client.generate([Message(role="user", content="Do task")], on_thought=lambda _: None)


def test_http_client_sends_reasoning_effort_and_omits_frequency_penalty_by_default() -> None:
    captured: list[dict[str, Any]] = []

    def fake_transport(req: urllib.request.Request, timeout: int) -> _FakeHTTPResponse:
        assert req.data is not None
        captured.append(json.loads(req.data.decode("utf-8")))
        return _FakeHTTPResponse(
            json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}}]}).encode(
                "utf-8"
            )
        )

    cfg = AgentConfig(
        provider="local",
        model="gemma4:e4b",
        base_url="http://10.0.0.5:11434/v1",
        temperature=0.4,
        reasoning_effort="medium",
    )
    client = HTTPLLMClient(cfg, transport=fake_transport)
    client.generate([Message(role="user", content="Code")])

    assert captured[0]["temperature"] == 0.4
    assert captured[0]["reasoning_effort"] == "medium"
    assert "frequency_penalty" not in captured[0]

    cfg_pen = cfg.model_copy(update={"frequency_penalty": 0.1})
    HTTPLLMClient(cfg_pen, transport=fake_transport).generate([Message(role="user", content="Code")])
    assert captured[1]["frequency_penalty"] == 0.1
