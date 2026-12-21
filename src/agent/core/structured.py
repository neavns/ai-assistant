"""Resilient structured-output helper with bounded schema-repair retries."""

from __future__ import annotations

from typing import TypeVar

from pydantic import BaseModel, ValidationError

from agent.core.schemas import add_usage
from agent.llm.base import LLMClient, Message, RepetitionLoopError, StreamCallback, TokenUsage
from agent.persistence.telemetry import TelemetryLogger
from agent.persistence.transcript import TranscriptLogger

T = TypeVar("T", bound=BaseModel)


def _extract_json_object(text: str) -> str:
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


def generate_structured(
    *,
    client: LLMClient,
    prompt: str,
    system_instruction: str,
    schema: type[T],
    telemetry: TelemetryLogger | None = None,
    transcript: TranscriptLogger | None = None,
    role: str = "",
    prompt_version: str | None = None,
    stage: str = "",
    max_retries: int = 2,
    on_thought: StreamCallback | None = None,
) -> tuple[T, TokenUsage, float, int]:
    """Call client.generate with response_schema and retry on JSON/timeout/repetition errors."""
    messages = [Message(role="user", content=prompt)]
    total_usage = TokenUsage()
    total_latency = 0.0
    calls = 0
    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            response = client.generate(
                messages,
                system_instruction=system_instruction,
                response_schema=schema,
                on_thought=on_thought,
            )
        except (RepetitionLoopError, TimeoutError) as exc:
            calls += 1
            last_error = exc
            if attempt >= max_retries:
                break
            messages = [
                Message(
                    role="user",
                    content=(
                        f"{prompt[:4000]}\n\n"
                        f"[Previous attempt failed ({exc}). Keep reasoning minimal and "
                        f"immediately output ONLY valid {schema.__name__} JSON.]"
                    ),
                )
            ]
            continue

        calls += 1
        total_usage = add_usage(total_usage, response.usage)
        total_latency += response.latency_ms
        if telemetry:
            telemetry.log_llm_call(
                response,
                prompt_version=prompt_version,
                metadata={"stage": stage, "attempt": attempt + 1},
            )
        if transcript:
            transcript.log_llm_turn(
                response,
                role=role,
                stage=stage,
                turn=attempt + 1,
                prompt_version=prompt_version,
            )

        if isinstance(response.parsed, schema):
            return response.parsed, total_usage, round(total_latency, 2), calls

        try:
            parsed = schema.model_validate_json(_extract_json_object(response.text))
            return parsed, total_usage, round(total_latency, 2), calls
        except (ValidationError, ValueError) as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            err_detail = str(exc)[:400]
            messages.append(Message(role="model", content=response.text or "(empty response)"))
            messages.append(
                Message(
                    role="user",
                    content=(
                        f"Your previous response failed {schema.__name__} JSON validation:\n"
                        f"{err_detail}\n\n"
                        "Return ONLY a single valid JSON object matching the required schema."
                    ),
                )
            )

    assert last_error is not None
    raise last_error
