# ADR-0001: Flat `.agent/` Storage Instead of a Vector Store

- **Status**: Accepted
- **Date**: 2026-12-21

## Context

As conversations and tool loops grow longer, we need persistent storage for verbatim transcripts, thoughts, actions, and working context without adding heavy infrastructure or breaking the repository's minimal dependency policy (`agents.md`).

## Decision

Store all agent state as flat, human-readable files inside the project's `.gitignore`d `.agent/` directory:
- `project.json` — project metadata
- `context.json` — compact working context, active session pointer, and unfinished plan checkpoint
- `history.jsonl` — lightweight telemetry and `workflow_run` metrics
- `sessions/<session_id>.jsonl` — append-only verbatim log (messages, thoughts, tool calls/results, actions, compaction events)

Keep verbatim transcripts **separate** from `history.jsonl` so telemetry and eval metric scans remain fast, and keep `.agent/sessions/<id>.jsonl` write-only during normal startup (only `context.json` is loaded on boot).

## Alternatives Considered

- **Vector store / RAG (Chroma, FAISS, etc.)**: Adds dependencies, indexing complexity, and latency; fuzzy semantic retrieval frequently surfaces stale code snippets or failed prior approaches in coding tasks where exact file state and recency matter most.
- **SQLite immediately**: Clean option for later if cross-session querying becomes heavy, but JSON/JSONL is simpler to inspect, diff, and test right now.
- **Embedding transcripts inside `history.jsonl`**: Would bloat `history.jsonl` to megabytes and slow down `load_recent_runs` and `evals/metrics.py`.

## Consequences

- Zero new dependencies; trivially inspectable with standard CLI tools (`jq`, `rg`, `tail`).
- Compaction is non-destructive because raw history is always preserved on disk.
- If full-text search across older compacted sessions is ever needed, we can add a stdlib regex scanner or SQLite FTS5 over `.agent/sessions/` without introducing embeddings.
