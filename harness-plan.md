# Harness Improvement Plan (`harness-plan.md`)

Follow-up roadmap to [plan.md](./plan.md) focused on improving execution quality, reliability, and speed for **local LLMs** (12B–32B) while simultaneously cutting latency and token cost for **frontier models** (Neon).

---

## 1. Problem Statement

Phases 1–6 established a working `Orchestrator → Worker → Reviewer` architecture with persistence and evaluations. Testing against local models exposed four structural bottlenecks in the v1 harness:

1. **Too many LLM handoffs**: Even a simple 1-file fix takes 8+ separate LLM calls (`intent → inspect → plan → worker → task review inspect → task verdict → final review inspect → final verdict`). Every extra call compounds small-model error rates and latency.
2. **LLM-driven verification instead of deterministic checks**: The Reviewer spends multiple tool turns deciding what to inspect and run rather than receiving exact diffs and test output upfront.
3. **Brittle editing and delayed syntax feedback**: Exact-string `edit_file` frequently fails on smaller models, and syntax errors (e.g., stray braces) are not surfaced immediately after the edit.
4. **Noisy multi-turn context**: Repeated `read_file` outputs and stale history accumulate inside the tool loop, causing smaller reasoning models to lose track of the current file state and spin.

---

## 2. Guiding Principles

- **Stay minimal**: Keep following [agents.md](./agents.md) — Python standard library first (`difflib`, `ast`, `py_compile`, `json`), small files (≤ 200 lines), no heavy frameworks.
- **Deterministic before LLM**: Anything Python can compute or verify cheaply (repo tree, syntax checks, unified diffs, test execution) should happen in Python rather than burning LLM turns.
- **Eval-driven**: Measure every tier with `make eval --baseline ...` on both a local model and Neon before and after changes.

---

## 3. Improvement Roadmap

### Tier 1 — Fast Feedback & Fewer Handoffs (Highest Immediate ROI)

**Objective:** Catch mistakes on the turn they happen and eliminate unnecessary LLM calls.

#### 1.1 Instant syntax checks in file write/edit tools
- Add a lightweight `check_syntax(path)` helper in `tools/safety.py` (or `tools/verify.py`):
  - `.py`: `ast.parse()` (instant, in-process, zero subprocess overhead).
  - `.json`: `json.loads()`.
  - `.js` / `.mjs`: `node --check <file>` (when `node` is available on `PATH`, short timeout).
- Call `check_syntax` automatically at the end of `write_file`, `edit_file`, and `replace_lines`.
- Append any syntax error directly to the tool's return string (e.g., `Updated gameEngine.js — WARNING: SyntaxError on line 291: Unexpected token '}'`) so the Worker fixes it on the very next turn.

#### 1.2 Line-range editing & smarter `edit_file` errors
- Add `replace_lines(path, start_line, end_line, new_text)` to `tools/files.py` and `tools/registry.py` (pairs directly with line-numbered `read_file` output).
- When `edit_file` fails to find `old_text`, return a short hint (e.g., closest matching line numbers via `difflib.get_close_matches`) so the model does not guess blindly or panic-overwrite the whole file.

#### 1.3 Zero-LLM repo map & fast-path orchestration
- Generate a compact project file tree in Python (`list_files`) before `UNDERSTANDING`:
  - If the project directory is **empty**, skip the Orchestrator's read-only `inspect_codebase` tool loop entirely and go straight to `PLANNING`.
  - If non-empty, inject the repo tree directly into `inspect_codebase` / `create_plan` so the Orchestrator doesn't waste turn 1 calling `list_files`.
- **Skip duplicate `FINAL_REVIEW`** when a plan contains only **1 task** and that task already passed `TASK_REVIEW` (with acceptance criteria already checked).

**Deliverable:** Measurable drop in turns, latency, and syntax-related failures on `make eval`.

---

### Tier 2 — Diff-Based Review, Context Hygiene & Rollback

**Objective:** Give Workers and Reviewers clean, non-contradictory signal and prevent broken partial edits from poisoning retries.

#### 2.1 Python file snapshots & 1-shot diff-based Review
- Snapshot project text files in memory (path → content) right before each Worker task starts.
- After the Worker finishes, compute exact unified diffs (`difflib.unified_diff`) for all created/modified/deleted files, plus run any auto-detected deterministic verifier (`pytest`, `npm test`, `node --check`).
- Pass the **exact diff + verification output** directly to `ReviewerAgent` so it can produce a `ReviewVerdict` in **1 structured LLM call** instead of a 4–6 turn inspection loop (keeping read-only tools as an optional fallback only when diffs are truncated).

#### 2.2 In-loop context pruning & deduplication
- Inside `core/loop.py`, deduplicate `read_file` results: when a file is re-read or modified by `write_file`/`edit_file`/`replace_lines`, replace older `read_file` tool outputs for that same path with a 1-line stub (`[superseded by newer read/edit of <path>]`).
- Stub bulky tool outputs older than N turns (e.g., 4 turns) so local models with smaller context windows stay focused on current state.

#### 2.3 Clean rollback on exhausted/failed tasks
- Reuse the pre-task file snapshot to offer clean rollback (restore modified files and remove newly created files) if a Worker exhausts `max_tool_turns` or fails irrecoverably before a rework attempt starts.

**Deliverable:** 1-shot diff-grounded reviews, flat in-loop token growth, and zero leftover broken edits across retries.

---

### Tier 3 — Role-Based Model Routing & Eval-Driven Tuning

**Objective:** Match the right model to each role and validate improvements systematically.

#### 3.1 Per-role model & provider routing
- Extend `AgentConfig` (`config.py`) with optional per-role overrides:
  - `AGENT_ORCHESTRATOR_MODEL` / `AGENT_ORCHESTRATOR_PROVIDER`
  - `AGENT_WORKER_MODEL` / `AGENT_WORKER_PROVIDER`
  - `AGENT_REVIEWER_MODEL` / `AGENT_REVIEWER_PROVIDER`
- Enables high-leverage combinations:
  - **Hybrid cloud + local**: Frontier model (Neon) for Orchestrator & Reviewer (<15% of tokens), free local coder (`qwen2.5-coder:14b`, `devstral`, `qwen3:30b-a3b`) for Workers (~85% of tokens).
  - **All-local split**: Reasoning model for planning/review + non-reasoning coder for fast, loop-free file editing.

#### 3.2 Expanded evaluation suite
- Grow `evals/cases/dataset.py` from 4 to 12–15 deterministic cases covering:
  - Multi-file Python and JS/HTML tasks (including browser/CORS/syntax scenarios).
  - Bug fixing with failing test suites.
  - Refactoring with regression tests.
  - Follow-up modification cases (testing persisted context without stale-context confusion).
- Track baselines per model in `.eval_results/` and compare every harness change with `agent-eval compare`.

**Deliverable:** Reproducible multi-model benchmark matrix proving harness gains across both local and frontier models.

---

## 4. Success Metrics (Tracked via `make eval`)

| Metric | Target Direction |
| --- | --- |
| Deterministic `pass_rate` (local 12B–32B) | Increase significantly (goal: ≥ 75% on builtin suite) |
| Deterministic `pass_rate` (Neon) | Maintain ≥ 95–100% |
| Average turns per eval case | Reduce by ≥ 40% |
| Review rejection / rework retries | Reduce via instant syntax feedback & diff-based review |
| Total tokens & latency per case | Reduce by ≥ 35% on both local and Neon |
