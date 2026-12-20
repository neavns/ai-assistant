# Harness Improvement Plan (`harness-plan.md`)

Follow-up roadmap to [plan.md](./plan.md) focused on improving execution quality, reliability, and speed for **local LLMs** (12B–32B) while simultaneously cutting latency and token cost for **frontier models** (Neon).

---

## 1. Problem Statement

Phases 1–6 established a working `Orchestrator → Worker → Reviewer` architecture with persistence and evaluations. Testing against local models exposed five structural bottlenecks in the v1 harness:

1. **Too many LLM handoffs**: Even a simple 1-file fix takes 8+ separate LLM calls (`intent → inspect → plan → worker → task review inspect → task verdict → final review inspect → final verdict`). Every extra call compounds small-model error rates and latency.
2. **LLM-driven verification instead of deterministic checks**: The Reviewer spends multiple tool turns deciding what to inspect and run rather than receiving exact diffs and test output upfront.
3. **Brittle editing and delayed syntax feedback**: Exact-string `edit_file` frequently fails on smaller models, large files cannot be read in line ranges beyond `max_output_chars`, and syntax errors (e.g., stray braces) are not surfaced immediately after the edit.
4. **Noisy multi-turn context**: Repeated `read_file` outputs and stale history accumulate inside the tool loop, causing smaller reasoning models to lose track of the current file state and spin.
5. **Fragile local-model failure handling**: Malformed structured JSON, broken tool-call JSON arguments, 2-step ping-pong tool loops, repetition aborts, or unbounded thinking tokens currently crash the entire workflow instead of recovering cleanly.

---

## 2. Guiding Principles

- **Stay minimal & modular**: Keep following [AGENTS.md](./AGENTS.md) — Python standard library first (`difflib`, `ast`, `py_compile`, `json`), small files (≤ 200 lines, hard cap ~250), no heavy frameworks. Place new snapshot, diff, rollback, and verification logic in dedicated modules (`tools/snapshot.py`, `tools/verify.py`) rather than growing `orchestrator.py` or `http_client.py` further.
- **Deterministic before LLM**: Anything Python can compute or verify cheaply (repo tree, syntax checks, unified diffs, test execution) should happen in Python rather than burning LLM turns.
- **Eval-driven**: Measure every tier with `make eval ARGS="--baseline ..."` on both a local model and Neon before and after changes.

---

## 3. Improvement Roadmap

### Prerequisite — Baseline Turn & Call Instrumentation

Before implementing Tier 1, add total LLM call counts and total turns (Orchestrator + Worker + Reviewer) to `WorkflowResult`, `CaseEvalResult`, `EvalReport`, and `BaselineDiff`. Currently only Worker `TaskResult.turns` is tracked, which prevents measuring the turn-reduction targets in Section 4.

---

### Tier 1 — Fast Feedback, Fewer Handoffs & Local Resilience (Highest Immediate ROI)

**Objective:** Catch mistakes on the turn they happen, eliminate unnecessary LLM calls, and prevent local-model formatting/loop glitches from crashing runs.

#### 1.1 Instant syntax checks in file write/edit tools
- Wire `check_syntax(path)` in `tools/verify.py` (already drafted) into `write_file`, `edit_file`, and `replace_lines`:
  - `.py`: `ast.parse()` (instant, in-process, zero subprocess overhead).
  - `.json`: `json.loads()`.
  - `.js` / `.mjs` / `.cjs`: `node --check <file>` (when `node` is available on `PATH`, short timeout). Handle browser ES modules cleanly so `.js` files using `import`/`export` without `"type": "module"` in `package.json` do not trigger false-positive `SyntaxError` warnings (e.g., retry with module-mode syntax check when the error is `Cannot use import statement outside a module`).
- Append any syntax warning directly to the tool's return string (e.g., `Updated gameEngine.js — WARNING: SyntaxError on line 291: Unexpected token '}'`) so the Worker fixes it on the very next turn, and surface syntax warnings in UI/telemetry without marking a successful write as a failed write.

#### 1.2 Line-range reading/editing & smarter `edit_file` errors
- Add optional `start_line` and `end_line` (1-indexed, inclusive) parameters to `read_file` so Workers can inspect sections of files larger than `max_output_chars`.
- Add `replace_lines(path, start_line, end_line, new_text)` (1-indexed, inclusive) to `tools/files.py` and `tools/registry.py`, pairing directly with line-numbered `read_file` output.
- Return a compact post-edit context snippet (±3 lines with updated line numbers) from `replace_lines` (and optionally `edit_file`) so sequential edits do not silently corrupt the file due to shifted line numbers.
- When `edit_file` fails to find `old_text`, return a short hint: closest matching line numbers via `difflib.get_close_matches`, and an explicit warning if `old_text` appears to contain `N: ` line-number prefixes copied from `read_file`.

#### 1.3 Zero-LLM repo map & fast-path orchestration
- Generate a compact project file tree in Python (`list_files`) **before** `classify_intent` (or ignore `.agent/` and auto-generated `.gitignore` when checking emptiness, since `ensure_agent_dir()` creates `.gitignore` on the first telemetry log):
  - If the project directory is **empty**, skip the Orchestrator's read-only `inspect_codebase` tool loop entirely and go straight to `PLANNING`.
  - If non-empty, inject the repo tree directly into `inspect_codebase` / `create_plan` so the Orchestrator doesn't waste turn 1 calling `list_files`.
- Allow skipping the separate `classify_intent` call when unnecessary (e.g., in non-interactive eval runs or by allowing `create_plan` to handle `reply_only`/`cancel` directly) to eliminate another mandatory LLM handoff.
- **Skip duplicate `FINAL_REVIEW`** when the initial root plan contains only **1 task** (`not preserve` and `len(root_plan.tasks) == 1`) and that task already passed `TASK_REVIEW`. Never skip `FINAL_REVIEW` after a 1-task fix plan (`preserve = True`) following a multi-task rejection. When skipping `FINAL_REVIEW`, pass the original `user_request` and acceptance-criteria verification prompt into `review_task` so acceptance criteria are verified with full rigor.

#### 1.4 Local-model output & loop resilience
- Add a bounded 1–2 retry schema-repair wrapper around structured LLM calls (`IntentDecision`, `Plan`, `ReviewVerdict`) so malformed JSON or minor Pydantic `ValidationError`s recover instead of crashing the workflow.
- In `http_client.py`, surface malformed tool-call JSON arguments as an explicit tool error (`Error: Malformed JSON arguments for '<tool>'`) instead of silently returning `{}` from `_parse_json_args`.
- Handle `_is_repeating_thought` aborts gracefully (retry the turn with a concise nudge or fail/roll back the task cleanly) instead of raising an unhandled `RuntimeError`.
- Extend `core/loop.py` repeat detection from consecutive-only (`A → A`) to a small sliding window that also catches 2-step ping-pong loops (`A → B → A → B`).
- Add configurable `max_tokens` (and optional reasoning/thinking disable for trivial structured calls like `classify_intent` or `ReviewVerdict`) in `http_client.py` so local reasoning models do not exhaust the 180s HTTP timeout.

**Deliverable:** Measurable drop in turns, latency, crash rate, and syntax-related failures on `make eval`.

---

### Tier 2 — Diff-Based Review, Context Hygiene & Rollback

**Objective:** Give Workers and Reviewers clean, non-contradictory signal and prevent broken partial edits from poisoning retries.

#### 2.1 Python file snapshots (`tools/snapshot.py`) & 1-shot diff-based Review
- Capture lightweight in-memory snapshots before execution, skipping `EXCLUDED_DIRS`, binary files, and files above a safe size cap (e.g., 512KB), while also recording the full set of non-excluded file paths:
  - Keep a **workflow-level snapshot** (taken once before task 1) for cumulative `FINAL_REVIEW` diffs on multi-task plans.
  - Keep a **per-task snapshot** (taken right before each Worker task) for task-level review and rollback.
- After the Worker finishes, compute exact unified diffs (`difflib.unified_diff`) for all created/modified/deleted files, plus run an auto-detected deterministic verifier:
  - Always run `check_syntax` on all created/modified files.
  - Run project tests non-interactively when detected (`sys.executable -m pytest` or project `.venv`, `node --test`, or `npm test` with `CI=true` and a short timeout to avoid watch-mode hangs).
- Pass the **exact diff + verification output** directly to `ReviewerAgent` so it can produce a `ReviewVerdict` in **1 structured LLM call** instead of a 4–6 turn inspection loop (keeping read-only tools as an explicit fallback only when diffs are truncated beyond a char cap).

#### 2.2 Cache-aware in-loop context pruning & deduplication
- Inside `core/loop.py`, deduplicate `read_file` results keyed by `(path, start_line, end_line)` on reads, and supersede all prior `read_file` outputs for `path` whenever `write_file`/`edit_file`/`replace_lines` modifies that file with a 1-line stub (`[superseded by newer read/edit of <path>]`).
- Prune bulky stale outputs (`list_files`, `search_files`, old superseded reads) **only when accumulated context exceeds a threshold**—preserving the latest read of each active file and the most recent `execute_command` output—so pruning does not unnecessarily invalidate prefix KV caches on every turn. Validate latency impact explicitly on local models via `make eval`.

#### 2.3 Clean rollback on exhausted/failed tasks
- Reuse the per-task snapshot (text contents + recorded path set) in `tools/snapshot.py` to restore modified files, delete newly created files (including non-text files), and prune newly created empty directories—while strictly preserving `.agent/`.
- Apply rollback selectively:
  - **Do roll back** when a Worker exhausts `max_tool_turns`, aborts due to a local-model error/repetition loop (optionally routing into a fresh retry under `task_retry_limit`), or fails irrecoverably after exhausting retries so the workspace is left clean.
  - **Do not** blindly roll back on normal Reviewer-rejected `REWORK`, where incremental fixes preserve valid prior edits.

**Deliverable:** 1-shot diff-grounded reviews, flat in-loop token growth without KV-cache regressions, and zero leftover broken edits from crashed or exhausted tasks.

---

### Tier 3 — Role-Based Model Routing & Eval-Driven Tuning

**Objective:** Match the right model to each role and validate improvements systematically.

#### 3.1 Per-role model, provider, & cost routing
- Extend `AgentConfig` (`config.py`) with optional per-role overrides:
  - `AGENT_ORCHESTRATOR_MODEL` / `AGENT_ORCHESTRATOR_PROVIDER` (plus optional `_BASE_URL`, `_TEMPERATURE`)
  - `AGENT_WORKER_MODEL` / `AGENT_WORKER_PROVIDER` (plus optional `_BASE_URL`, `_TEMPERATURE`)
  - `AGENT_REVIEWER_MODEL` / `AGENT_REVIEWER_PROVIDER` (plus optional `_BASE_URL`, `_TEMPERATURE`)
- Add a shared client builder (`build_role_clients`) used by both `cli.py` and `evals/cli.py`.
- Fix cost and telemetry attribution across `persistence/telemetry.py`, `orchestrator.py`, and `evals/runner.py`:
  - Sum **per-call** costs using each call's actual `(provider, model)` instead of recalculating from aggregate tokens × a single `config.model`.
  - Remove the global `AGENT_PROVIDER == "local"` short-circuit in `estimate_cost_usd` so hybrid cloud + local runs report accurate cloud spend and `$0` for local calls.
  - Record per-role models/providers in `EvalReport`.
- Enables high-leverage combinations:
  - **Hybrid cloud + local**: Frontier model (Neon) for Orchestrator & Reviewer (<15% of tokens), free local coder (`qwen2.5-coder:14b`, `devstral`, `qwen3:30b-a3b`) for Workers (~85% of tokens).
  - **All-local split**: Reasoning model for planning/review + non-reasoning coder at low temperature for fast, loop-free file editing.

#### 3.2 Expanded evaluation suite
- Extend `EvalCase` (`evals/cases/dataset.py`) and `evals/runner.py` to support multi-turn follow-up prompts (`prompts: list[str]`) executed sequentially against the same `ProjectStore`.
- Grow `evals/cases/dataset.py` from 4 to 12–15 deterministic, offline-safe cases (no network `npm install`) covering:
  - Multi-file Python and vanilla JS/HTML tasks (including browser ESM/syntax scenarios verified with `node --check` / `node --test`).
  - Bug fixing with failing test suites.
  - Refactoring with regression tests.
  - Follow-up modification cases (testing persisted context without stale-context confusion).
- Support `--runs N` (or deterministic `temperature=0.0` eval mode) to control local-model sampling variance.
- Track baselines per model in `.eval_results/` and compare every harness change with `make eval ARGS="--baseline <path>"` or `agent-eval compare`.

**Deliverable:** Reproducible multi-model benchmark matrix proving harness gains across both local and frontier models.

---

## 4. Success Metrics (Tracked via `make eval ARGS="--baseline ..."`)

| Metric | Target Direction |
| --- | --- |
| Deterministic `pass_rate` (local 12B–32B) | Increase significantly (goal: ≥ 75% on builtin suite) |
| Deterministic `pass_rate` (Neon) | Maintain ≥ 95–100% |
| Average total turns & LLM calls per eval case | Reduce by ≥ 40% |
| Crash / parse-error rate (local) | Reduce to ~0% via schema repair & loop recovery |
| Review rejection / rework retries | Reduce via instant syntax feedback & diff-based review |
| Total tokens & latency per case | Reduce by ≥ 35% on both local and Neon |
