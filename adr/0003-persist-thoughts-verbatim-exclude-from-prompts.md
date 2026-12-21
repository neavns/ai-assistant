# ADR-0003: Persist Raw Model Thoughts Verbatim, Exclude from Prompts

- **Status**: Accepted
- **Date**: 2026-12-21

## Context

Both `GenAIClient` and `HTTPLLMClient` already extract `LLMResponse.thoughts` and stream them to the terminal, but thoughts are immediately discarded afterward. Diagnosing why a model—especially a local reasoning model—looped, misread a requirement, or chose a bad edit is difficult without the reasoning trace.

## Decision

Record `response.thoughts` verbatim inside `.agent/sessions/<session_id>.jsonl` on every LLM turn alongside `role`, `stage`, `turn`, `model`, `prompt_version`, `usage`, and resulting `tool_calls`/`text`.

**Never** re-inject raw `thoughts` into the message history sent back to the model on subsequent turns.

## Alternatives Considered

- **Discard thoughts after streaming (current behavior)**: Zero disk cost, but loses the highest-signal debugging data for prompt/harness tuning and eval post-mortems.
- **Include prior thoughts in conversation messages**: Rapidly bloats context windows, degrades reasoning quality, and violates provider guidance for reasoning models.

## Consequences

- Full offline observability into agent decision-making across Orchestrator, Worker, and Reviewer calls without increasing prompt token consumption.
- Enables future tooling or eval dashboards to inspect the exact thought trace behind failed cases.
