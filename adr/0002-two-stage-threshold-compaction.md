# ADR-0002: Two-Stage Threshold-Based Context Compaction

- **Status**: Accepted
- **Date**: 2026-12-21

## Context

Long Worker tool loops and multi-turn runs accumulate bulky file reads, command outputs, and exploration turns. Local models (8K–64K windows) silently overflow or degrade, while frontier models (128K–1M windows) suffer latency, cost, and context rot well before hitting their raw token limit. Mutating message prefixes on every turn also invalidates KV caches.

## Decision

Implement **non-destructive, two-stage compaction** driven by actual context load (`input_tokens / effective_window`, falling back to `chars / 4`):
1. **Stage 1 — Deterministic micro-pruning (~60% load)**: Stub superseded `read_file` outputs and older bulky `list_files`, `search_files`, and `execute_command` `tool_results` (preserving exit code + error tail), keeping the newest 2–3 turns untouched.
2. **Stage 2 — Structured LLM compaction (~75–80% load)**: If load stays above threshold after Stage 1, summarize older complete turns into a Pydantic `CompactionCheckpoint` (goal, decisions, modified files, findings, failed approaches, remaining work) pinned with the deterministic Action Ledger, replacing those turns with a single `user` checkpoint message plus the newest turns verbatim.

Support an optional cheaper/faster compaction model via `AGENT_COMPACTION_MODEL` / `AGENT_COMPACTION_PROVIDER` (defaulting to the active role's client).

Enforce explicit guardrails:
- Never mutate `tool_calls` args or `thought_signature`, and always cut on complete turn boundaries so Gemini API tool-call/result validation never fails.
- Cap effective active context on huge-context models (`min(context_window * threshold, max_active_context_tokens)`).
- Enforce a cooldown (2–3 turns), max compactions per loop (2–3), and minimum token savings floor (15%) to prevent compaction thrashing on tiny local windows.
- Display the configured `context_window` at startup and live `ctx %` per turn so mismatches with local server `num_ctx` are caught immediately.

## Alternatives Considered

- **Sliding window truncation (drop oldest messages)**: Cheap, but loses early constraints, decisions, and failed-attempt memory, causing models to repeat mistakes.
- **Per-turn aggressive pruning**: Harms local-model prompt-cache (KV cache) hit rates.
- **LLM summarization on every threshold hit without Stage 1**: Wastes LLM calls when stubbing old command/read outputs alone frees enough space.

## Consequences

- Preserves KV-cache stability across normal turns; compacts only at high-water marks down to low-water marks.
- Compaction impact (`before → after` tokens, count, peak load) is directly measurable in terminal output, `history.jsonl`, and `make eval` reports.
