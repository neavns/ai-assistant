"""Tests for agent.llm.genai using a fake SDK client (offline)."""

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from agent.config import AgentConfig
from agent.llm.base import Message
from agent.llm.genai import GenAIClient


class _SamplePlan(BaseModel):
    objective: str


class _FakeModelsAPI:
    def __init__(self, raw_response: Any, stream_chunks: list[Any] | None = None) -> None:
        self.raw_response = raw_response
        self.stream_chunks = stream_chunks
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.raw_response

    def generate_content_stream(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        assert self.stream_chunks is not None
        return iter(self.stream_chunks)


def test_genai_client_requires_api_key() -> None:
    config = AgentConfig(api_key=None)
    with pytest.raises(ValueError, match="Missing API key"):
        GenAIClient(config)


def test_genai_client_generate_extracts_usage_and_text() -> None:
    raw = SimpleNamespace(
        text="Hello from Neon!",
        usage_metadata=SimpleNamespace(
            prompt_token_count=12,
            candidates_token_count=8,
            total_token_count=20,
        ),
        parsed=None,
    )
    models_api = _FakeModelsAPI(raw)
    fake_sdk = SimpleNamespace(models=models_api)
    config = AgentConfig(model="neon-test", api_key="fake-key")

    client = GenAIClient(config, sdk_client=fake_sdk)
    resp = client.generate(
        [Message(role="user", content="Say hi")],
        system_instruction="Be brief.",
    )

    assert resp.text == "Hello from Neon!"
    assert resp.model == "neon-test"
    assert resp.usage.input_tokens == 12
    assert resp.usage.output_tokens == 8
    assert resp.usage.total_tokens == 20
    assert resp.latency_ms >= 0.0
    assert len(models_api.calls) == 1
    assert models_api.calls[0]["config"].system_instruction == "Be brief."


def test_genai_client_streams_thoughts_and_tool_calls() -> None:
    thought_part = SimpleNamespace(thought=True, text="Need to write file.", function_call=None)
    fc_part = SimpleNamespace(
        thought=False,
        text=None,
        function_call=SimpleNamespace(name="write_file", args={"path": "a.py", "content": "x=1"}, id="c1"),
        thought_signature=b"sig-123",
    )
    chunks = [
        SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(parts=[thought_part]))],
            usage_metadata=None,
        ),
        SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(parts=[fc_part]))],
            usage_metadata=SimpleNamespace(
                prompt_token_count=10, candidates_token_count=6, total_token_count=16
            ),
        ),
    ]
    models_api = _FakeModelsAPI(raw_response=None, stream_chunks=chunks)
    fake_sdk = SimpleNamespace(models=models_api)
    config = AgentConfig(model="neon-test", api_key="fake-key")

    streamed_thoughts: list[str] = []
    client = GenAIClient(config, sdk_client=fake_sdk)
    resp = client.generate(
        [Message(role="user", content="Write a.py")],
        on_thought=streamed_thoughts.append,
    )

    assert streamed_thoughts == ["Need to write file."]
    assert resp.thoughts == "Need to write file."
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "write_file"
    assert resp.tool_calls[0].thought_signature == b"sig-123"
    assert resp.usage.total_tokens == 16


def test_genai_client_structured_output_sets_schema() -> None:
    parsed_plan = _SamplePlan(objective="Ship Phase 1")
    raw = SimpleNamespace(
        text='{"objective": "Ship Phase 1"}',
        usage_metadata=None,
        parsed=parsed_plan,
    )
    models_api = _FakeModelsAPI(raw)
    fake_sdk = SimpleNamespace(models=models_api)
    config = AgentConfig(model="neon-test", api_key="fake-key")

    client = GenAIClient(config, sdk_client=fake_sdk)
    resp = client.generate(
        [Message(role="user", content="Plan")],
        response_schema=_SamplePlan,
    )

    assert resp.parsed == parsed_plan
    sent_config = models_api.calls[0]["config"]
    assert sent_config.response_mime_type == "application/json"
    assert sent_config.response_schema is _SamplePlan


def test_genai_client_passes_reasoning_effort_to_thinking_config() -> None:
    raw = SimpleNamespace(text="ok", usage_metadata=None, parsed=None)
    models_api = _FakeModelsAPI(raw)
    fake_sdk = SimpleNamespace(models=models_api)

    cfg_low = AgentConfig(model="gemini-2.5-flash", api_key="k", reasoning_effort="low")
    GenAIClient(cfg_low, sdk_client=fake_sdk).generate([Message(role="user", content="hi")])
    tc_low = models_api.calls[0]["config"].thinking_config
    assert tc_low.thinking_level.value == "LOW"
    assert tc_low.include_thoughts is True

    cfg_none = AgentConfig(model="gemini-2.5-flash", api_key="k", reasoning_effort="none")
    GenAIClient(cfg_none, sdk_client=fake_sdk).generate([Message(role="user", content="hi")])
    tc_none = models_api.calls[1]["config"].thinking_config
    assert tc_none.include_thoughts is False
    assert tc_none.thinking_budget == 0
