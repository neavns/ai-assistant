"""Shared LLM client factory supporting per-role model and provider routing."""

from __future__ import annotations

from dataclasses import dataclass

from agent.config import AgentConfig
from agent.llm.base import LLMClient
from agent.llm.genai import GenAIClient
from agent.llm.http_client import HTTPLLMClient


@dataclass(frozen=True)
class RoleClients:
    """Resolved LLMClient instances for each agent role."""

    orchestrator: LLMClient
    worker: LLMClient
    reviewer: LLMClient
    compaction: LLMClient | None = None


def build_client(config: AgentConfig) -> LLMClient:
    """Instantiate a single LLMClient for the given AgentConfig."""
    if config.provider == "local":
        return HTTPLLMClient(config)
    return GenAIClient(config)


def build_role_clients(config: AgentConfig) -> RoleClients:
    """Build per-role LLMClients, reusing instances when role configs are identical."""
    cache: dict[tuple[object, ...], LLMClient] = {}

    def _get(role_cfg: AgentConfig) -> LLMClient:
        key = (
            role_cfg.provider,
            role_cfg.model,
            role_cfg.base_url,
            role_cfg.temperature,
            role_cfg.frequency_penalty,
            role_cfg.max_tokens,
            role_cfg.reasoning_effort,
            role_cfg.max_thought_chars,
        )
        if key not in cache:
            cache[key] = build_client(role_cfg)
        return cache[key]

    return RoleClients(
        orchestrator=_get(config.for_role("orchestrator")),
        worker=_get(config.for_role("worker")),
        reviewer=_get(config.for_role("reviewer")),
        compaction=(
            _get(config.for_role("compaction"))
            if config.compaction_model is not None
            else None
        ),
    )
