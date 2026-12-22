# Mini Agentic Coding Workflow

A minimal, framework-free multi-agent coding assistant written in Python (`google-genai`, Pydantic, Typer, Rich). Python owns the workflow state machine, safety boundaries, verification, and context management—supporting both cloud models (Google GenAI) and local OpenAI-compatible servers (Ollama, LM Studio, llama.cpp, vLLM), including hybrid per-role routing.

**Evaluation Dashboard:** https://neavns.github.io/ai-assistant/

---

## Architecture

```text
Terminal UI (Typer + Rich)
    │
    ▼
Orchestrator ───► Intent triage · Read-only inspection · Pydantic Plan · Replanning
    │
    ▼
Worker ─────────► Fresh context per task · File & shell tools · Instant syntax checks
    │             ActionLedger (loop/oscillation/stall guards) · Two-stage compaction
    ▼
Reviewer ───────► 1-shot diff + auto-verify (syntax/tests) · Read-only fallback
    │
    ▼
.agent/ Storage ► project.json · context.json · history.jsonl · sessions/<id>.jsonl
```

### Key Components

- **Orchestrator (`src/agent/agents/orchestrator.py`, `planner.py`)**: Triages intent (`proceed` / `reply_only` / `cancel`, `new_task` vs `follow_up`), inspects existing projects read-only, builds Pydantic-validated task plans with dependency validation and 1-shot repair, and coordinates sequential execution and rework via an explicit Python state machine (`core/state.py`).
- **Workers (`src/agent/agents/worker.py`, `core/loop.py`)**: Execute one task at a time with a fresh context, project-confined file tools (`read_file` with line ranges, `write_file`, `edit_file`, `replace_lines`, `list_files`, `search_files`), `execute_command`, instant syntax checks (`tools/verify.py`), and pre-task snapshots (`tools/snapshot.py`) for clean rollback on failed/exhausted attempts.
- **Reviewer (`src/agent/agents/reviewer.py`)**: Performs task-level and final acceptance reviews using exact unified diffs + deterministic syntax/test output in a single structured call, falling back to read-only inspection + shell tools when diffs are truncated.
- **Loop & Context Management (`core/actions.py`, `core/compaction.py`, `core/context.py`)**:
  - **Action Ledger**: Tracks tool calls, post-edit `sha256` file hashes, and command failure signatures to detect exact repeats, 2-step ping-pong, Do → Undo → Redo file oscillation, read-only spin, and repeated full-file rewrites.
  - **Two-Stage Compaction**: Tracks real `input_tokens / context_window` per turn; runs zero-LLM Stage 1 micro-pruning at ≥60% load and structured LLM Stage 2 compaction at ≥75% (with turn-boundary safety, Action Ledger pinning, cooldown, and anti-thrash floor).
- **Persistence (`.agent/`, automatically `.gitignore`d)**:
  - `project.json` — project metadata.
  - `context.json` — working summary, active session ID, and advisory `unfinished_run` checkpoint so typing `continue` resumes failed multi-task workflows even across restarts.
  - `history.jsonl` — lightweight telemetry (tokens, latency, cost, context load, compaction events) and `workflow_run` records for metrics/evals.
  - `sessions/<id>.jsonl` — append-only verbatim transcript including raw model `thoughts` (stored on disk only, never re-injected into prompts).
- **Safety Boundaries (`tools/safety.py`, `tools/shell.py`)**: Confines all file operations to `project_root`, excludes `.agent/` and `.git/`, caps tool outputs, enforces shell timeouts with process-group cleanup, and blocks destructive commands (`rm -rf /`, `git push`, `sudo`, etc.).

---

## How to Run

### 1. Setup

```bash
# Create .venv (Python 3.13) and install in editable mode
make setup

# Copy env template and configure your provider/model
cp .env-example .env
```

### 2. Configure `.env`

**Cloud (Google GenAI):**
```env
GEMINI_API_KEY=your-api-key
AGENT_PROVIDER=genai
AGENT_MODEL=gemini-2.5-flash
```

**Local server (LM Studio, Ollama, llama.cpp, vLLM):**
```env
AGENT_PROVIDER=local
AGENT_BASE_URL=http://localhost:11434/v1
AGENT_MODEL=qwen3.5-9b
AGENT_CONTEXT_WINDOW=32768
```

You can also mix models per role (`AGENT_ORCHESTRATOR_*`, `AGENT_WORKER_*`, `AGENT_REVIEWER_*`, `AGENT_COMPACTION_*`) and tune `AGENT_REASONING_EFFORT`, `AGENT_MAX_THOUGHT_CHARS`, and `AGENT_COMPACTION_THRESHOLD` — see [`.env-example`](./.env-example) for all options.

### 3. Start the Interactive CLI

```bash
# Run in current directory (loads .env)
make run

# Target a specific project directory
make run PROJECT=./my-project

# Start a fresh session (archives previous session log)
make run PROJECT=./my-project ARGS="--new"
```

Interactive commands: `continue` (resume unfinished work), `/clear` or `/new` (reset context & start a fresh session), `/exit` (quit).

---

## Testing & Evaluation

```bash
# Offline unit test suite (mocked LLMClient)
make test

# Aggregate runtime metrics from a project's .agent/history.jsonl
make metrics PROJECT=./my-project

# Run deterministic coding eval suite (saves JSON report to .eval_results/)
make eval

# Compare a model against a saved baseline
make eval ARGS="--provider local --model qwen3.5-9b --baseline .eval_results/<baseline>.json"

# Rebuild static HTML evaluation dashboard (docs/index.html)
make dashboard
```

---

## Design Docs & ADRs

- [architecture.md](./architecture.md) — Visual Mermaid architecture diagrams (agents, sequence, tool loop, state machine, storage)
- [plan.md](./plan.md) — Core multi-agent architecture and Phases 1–6 roadmap
- [harness-plan.md](./harness-plan.md) — Local-model reliability, diff-based review, and role routing
- [context-plan.md](./context-plan.md) — Verbatim transcripts, Action Ledger, and two-stage compaction
- [adr/README.md](./adr/README.md) — Architecture Decision Records (ADRs)
- [agents.md](./agents.md) — Engineering and modularity guidelines
