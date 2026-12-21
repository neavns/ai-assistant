# Context Management Plan (`context-plan.md`)

Follow-up roadmap to [plan.md](./plan.md) and [harness-plan.md](./harness-plan.md) focused on **long-running context management, verbatim observability, loop prevention, and reliable task continuation** across both local (8K–64K) and frontier (128K–1M) models.

See [adr/README.md](./adr/README.md) for the architectural decisions behind this design.

---

## 1. Problem Statement

Current harness gaps observed during real sessions and multi-model eval runs:

1. **Broken `"continue"` after failures**:
   - `cli.py` only appends to `prior_summaries` when `result.state == WorkflowState.COMPLETED`, so failed runs vanish from in-session memory.
   - `persistence/store.py` drops the active `Plan`, remaining unexecuted tasks, acceptance criteria, and full failure details—keeping only a truncated 140-char first line in `outstanding_issues`.
   - Typing `"continue"` leaves the Orchestrator guessing what was already done, what failed, and what remains.
2. **No context-window awareness or real compaction**:
   - `core/context.py` only stubs superseded `read_file` and old `list_files`/`search_files` outputs past a fixed `16,000`-char threshold.
   - It never tracks real `input_tokens / context_window`, never prunes bulky `execute_command` logs, and cannot summarize long histories before hitting local-model context ceilings.
3. **Ephemeral thoughts and transcripts**:
   - Both `GenAIClient` and `HTTPLLMClient` already populate `LLMResponse.thoughts`, but `core/loop.py` and `core/structured.py` discard them after terminal streaming. Raw conversation turns and tool payloads are not persisted for post-mortem analysis.
4. **Shallow loop detection**:
   - `core/loop.py` only checks exact `(tool_name, args_json)` repeats in an 8-item window (`A→A` or `A→B→A→B`), missing **Do → Undo → Redo** file oscillation across different edit tools and edit-thrashing against identical test errors.

---

## 2. Storage Layout (`.agent/`)

Keep everything flat, human-readable, `.gitignore`d, and Python stdlib-only (no vector store — see [ADR-0001](./adr/0001-flat-agent-storage-over-vector-store.md)):

```text
.agent/
├── project.json                 # Existing: project metadata
├── context.json                 # Updated: working summary + active_session_id + unfinished plan checkpoint
├── history.jsonl                # Existing: lightweight telemetry & eval metrics (stays fast to scan)
└── sessions/
    └── <session_id>.jsonl       # NEW: append-only verbatim log (messages, thoughts, actions, hashes, compactions)
```

- **Separation of concerns**: `.agent/sessions/<id>.jsonl` is the immutable source of truth (write-only during normal execution); `context.json` stays tiny and fast to read on startup; `history.jsonl` stays lightweight for `evals/metrics.py`.
- **Single active session**: One active session per project is auto-resumed on startup unless `--new` or `/new` is used, which archives the previous session file untouched and allocates a new `session_id` ([ADR-0005](./adr/0005-auto-resume-active-session-and-unfinished-plan.md)).

---

## 3. Core Guardrails

Every slice must enforce these six invariants:

1. **Gemini `thought_signature` & tool-pairing safety**:
   - Stage 1 micro-compaction mutates **only** `tool_results` (never assistant `tool_calls` args or `thought_signature`).
   - Stage 2 LLM compaction always cuts strictly between completed turns and collapses older turns into a single `user` checkpoint message—never leaving orphaned `tool_results` or synthetic `model` tool calls.
2. **Explicit local `context_window` visibility**:
   - Default conservatively for `local` models unless `AGENT_CONTEXT_WINDOW` (or per-role `AGENT_<ROLE>_CONTEXT_WINDOW`) is set, and print the active context window in the startup banner so mismatches with Ollama/llama.cpp `num_ctx` are immediately visible.
   - Cap active working context on huge-context cloud models via `effective_limit = min(int(context_window * threshold), max_active_context_tokens)` to avoid context rot and runaway cost.
3. **Anti-thrash compaction limits**:
   - Enforce a cooldown (minimum 2–3 turns between Stage 2 compactions), a max of 2–3 Stage 2 compactions per loop, and a minimum savings floor (<15% token reduction stops further re-compaction attempts).
4. **No false positives on legitimate file reverts**:
   - Single revert to the initial file hash (`H0 → H1 → H0`, e.g., removing debug prints) is logged but not treated as an abortable loop.
   - Flag **true oscillation** (`H0 → H1 → H0 → H1`, revisiting a non-initial state, or reverting while the same command error repeats): warn on 1st cycle, abort cleanly on repeat so `orchestrator.py` snapshot rollback + fresh retry takes over.
5. **Unfinished plan as advisory context**:
   - Frame saved unfinished-plan state as historical context unless the user's request continues it; clear it once a new plan starts or completes; always verify actual files on disk on `"continue"`.
6. **Module size discipline**:
   - Keep `core/loop.py` and `agents/orchestrator.py` lean by placing new functionality in small, isolated modules (`persistence/transcript.py`, `core/actions.py`, `core/compaction.py`, `prompts/compaction.py`) per [agents.md](./agents.md).

---

## 4. Implementation Slices

### Slice 1 — Verbatim Session Transcript & Reliable `"continue"` State

**Files**: `persistence/transcript.py` (new), `persistence/store.py`, `agents/orchestrator.py`, `agents/planner.py`, `cli.py`, `core/structured.py`

- Create `TranscriptLogger` (`persistence/transcript.py`) writing append-only JSONL records to `.agent/sessions/<session_id>.jsonl`:
  - Event types: `user_message`, `assistant_message`, `llm_turn` (includes `role`, `stage`, `turn`, `model`, `prompt_version`, `thoughts`, `text`, `tool_calls`, `usage`), `tool_result`, `action`, `compaction`.
  - Raw `thoughts` are persisted on disk only and never re-injected into subsequent LLM prompts ([ADR-0003](./adr/0003-persist-thoughts-verbatim-exclude-from-prompts.md)).
  - Keep session directory tidy with optional retention (e.g., retain latest 20 session files or no automatic deletion unless configured—keep simple and safe).
- Extend `ProjectContext` (`persistence/store.py`) with:
  - `active_session_id: str | None`
  - `unfinished_run: UnfinishedRunState | None` storing `user_request`, `plan`, `completed_task_ids`, `completed_summaries`, `failed_task_id`, `failure_reason`, `recent_actions`, and `pending_task_ids`.
- Wire startup & `"continue"` flow:
  - Auto-load `active_session_id` and `unfinished_run` on CLI startup (clear on `--new` / `/new` while preserving the old `.jsonl` file).
  - Record failed workflows in session context instead of dropping them in `cli.py`.
  - Include structured `unfinished_run` details in `format_context_brief()` so `classify_intent`, `inspect_codebase`, and `create_plan` know exactly what finished, what failed, and what remains.

**Tests**: `tests/persistence/test_transcript.py`, expanded `tests/persistence/test_store.py`, `tests/test_cli.py`, `tests/agents/test_orchestrator.py`.

---

### Slice 2 — Action Ledger & Do → Undo → Redo Detection

**Files**: `core/actions.py` (new), `core/loop.py`

- Create `ActionLedger` (`core/actions.py`) tracking every tool execution in a loop:
  - `ActionEntry(turn, tool, target, status, file_hash, command_sig)`
  - After any write tool (`write_file`, `edit_file`, `replace_lines`), compute `sha256` of target file bytes via stdlib `hashlib` (and capture initial pre-edit hash before the first write to that path).
  - After `execute_command`, compute a normalized `(command, exit_code, stderr_tail_hash)` signature.
- Implement deterministic loop detectors ([ADR-0004](./adr/0004-action-ledger-and-state-hash-loop-detection.md)):
  - Exact repeats (`A→A`) and 2-step ping-pong (`A→B→A→B`) (migrated from `core/loop.py` to shrink `loop.py`).
  - **File-state oscillation**: distinguish single return to `H0` from true cycles (`H0→H1→H0→H1` or revisiting non-initial hashes).
  - **Command-error thrashing**: 3+ identical failing command signatures without intervening successful progress.
- Graduated intervention:
  - 1st cycle/thrash: append targeted warning to the tool result naming the reverted turn/state.
  - 2nd cycle/thrash: abort loop with `exhausted=True` and concise reason so `orchestrator.py` rolls back cleanly and retries fresh.
- Export `format_compact_ledger()` for pinning into Stage 2 compaction checkpoints and `unfinished_run`.

**Tests**: `tests/core/test_actions.py`, expanded `tests/core/test_loop.py`.

---

### Slice 3 — Context Window Tracking & Two-Stage Compaction

**Files**: `config.py`, `llm/factory.py`, `core/context.py`, `core/compaction.py` (new), `prompts/compaction.py` (new), `core/loop.py`

- Configuration (`config.py` + `llm/factory.py`):
  - Add `context_window: int` (prefix-based defaults + `AGENT_CONTEXT_WINDOW` / `AGENT_<ROLE>_CONTEXT_WINDOW`), `compaction_threshold: float = 0.75`, `micro_prune_threshold: float = 0.60`, and `max_active_context_tokens: int = 100_000`.
  - Add optional `compaction_model: RoleModelConfig | None` (`AGENT_COMPACTION_MODEL`, `AGENT_COMPACTION_PROVIDER`, etc.) in `RoleClients`, falling back to the active role's client when unset.
- Token load measurement:
  - Compute `context_tokens` from latest `response.usage.input_tokens` (fallback: `estimate_chars(messages) // 4`).
  - `effective_window = min(context_window, max_active_context_tokens)`.
  - `load_pct = context_tokens / effective_window`.
- Two-stage compaction ([ADR-0002](./adr/0002-two-stage-threshold-compaction.md)):
  - **Stage 1 (Deterministic micro-pruning at ≥60%)**: Upgrade `core/context.py` to also truncate older `execute_command` `tool_results` (preserving exit code + last ~5 lines) while keeping the newest 2–3 turns untouched and never mutating `tool_calls`.
  - **Stage 2 (LLM structured compaction at ≥75–80%)**:
    - Triggered only if load remains above threshold after Stage 1, cooldown has passed, and `compactions_done < max_compactions`.
    - Summarize older complete turns into Pydantic `CompactionCheckpoint` (`goal`, `decisions`, `files_modified`, `key_findings`, `failed_approaches`, `remaining_work`) via `prompts/compaction.py` (`PROMPT_VERSION = "1.0"`).
    - Rebuild `messages` as `[original_task_prompt, checkpoint_user_message (with pinned ActionLedger summary), ...recent_verbatim_turns]`.
    - Log `compaction` event to transcript and telemetry (`before_tokens`, `after_tokens`, `saved_tokens`, `stage`, `model`).

**Tests**: `tests/core/test_compaction.py`, `tests/core/test_context.py`, `tests/test_config.py`.

---

### Slice 4 — Context Load Observability (UI, Telemetry & Evals)

**Files**: `ui.py`, `persistence/telemetry.py`, `core/schemas.py`, `evals/metrics.py`, `evals/runner.py`, `evals/dashboard.py`

- **Terminal UI** (`ui.py`):
  - Show active `ctx window` and resumed session status (if any) in startup banner.
  - Append `ctx XX% (14.2k/32k)` to `on_turn_metrics`.
  - Add `on_compaction(stage, before_tokens, after_tokens, window)` printing a single-line summary (`⚡ Compacted context (stage 2): 25.1k → 7.8k (78% → 24%)`).
- **Telemetry** (`persistence/telemetry.py`):
  - Include `context_tokens`, `context_window`, `context_load_pct` in `llm_call` metadata.
  - Add `log_compaction(...)` recording `stage`, `before_tokens`, `after_tokens`, `saved_tokens`, `model`, `latency_ms`.
- **Evals** (`evals/`):
  - Track `peak_context_load_pct`, `compaction_count`, and `tokens_saved_by_compaction` in `LoopResult`, `WorkflowResult`, `CaseEvalResult`, and `EvalReport`.
  - Add at least 1–2 eval cases specifically exercising long/multi-turn follow-up continuation (`"continue"` after partial work) and high-context tool loops.

**Tests**: `tests/evals/test_metrics.py`, `tests/evals/test_runner.py`, `tests/persistence/test_telemetry.py`.

---

## 5. Success Criteria

- Typing `"continue"` after a failed task (in-session or after restarting the CLI) accurately resumes remaining tasks without re-doing completed work or losing the failure reason.
- Long Worker loops on 16K–32K local models stay below context overflow via Stage 1 + Stage 2 compaction without thrashing or breaking Gemini `thought_signature` pairing.
- Do → Undo → Redo edit oscillation is detected deterministically and broken early, while single debug-print reverts are not falsely flagged.
- Every run leaves a complete verbatim transcript (including raw thoughts and actions) in `.agent/sessions/<id>.jsonl` while keeping `history.jsonl` and CLI startup fast.
- Context load (`%`) and compaction savings are visible live in the CLI and tracked in `make eval` reports.
