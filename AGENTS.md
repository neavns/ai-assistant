# Engineering Guidelines (`agents.md`)

This repository implements the minimal multi-agent coding assistant described in [plan.md](./plan.md). Follow these rules to keep the codebase small, readable, and easy to evolve.

---

## 1. Core Principles

- **Minimal by default**: Prefer the Python standard library (`pathlib`, `subprocess`, `json`, `typing`) over adding packages. Core dependencies are limited to `google-genai`, `pydantic`, `typer`, `rich`, and `pytest` unless explicitly approved.
- **No agent frameworks**: Do not introduce LangGraph, CrewAI, AutoGen, Google ADK, MCP, or RAG layers.
- **Python owns control flow**: State transitions, retry caps, and tool-call iteration limits live in Python (`core/state.py`, `core/loop.py`). The LLM makes bounded decisions inside the workflow, never outside it.
- **Build incrementally**: Only create modules needed for the current phase in `plan.md`. Do not scaffold empty placeholder files ahead of time.

---

## 2. File & Folder Structure

```text
agentic-workflow/
├── agents.md
├── plan.md
├── pyproject.toml
├── src/
│   └── agent/
│       ├── __init__.py
│       ├── cli.py                # Typer commands & interactive session loop
│       ├── ui.py                 # Rich output (plans, status, review feedback)
│       ├── config.py             # Runtime settings, model config, limits & timeouts
│       ├── llm/
│       │   ├── __init__.py
│       │   ├── base.py           # Minimal LLMClient protocol
│       │   └── genai.py          # google-genai client (Neon)
│       ├── core/
│       │   ├── __init__.py
│       │   ├── schemas.py        # Pydantic models (Plan, Task, ReviewVerdict, etc.)
│       │   ├── state.py          # Workflow state machine & retry counters
│       │   └── loop.py           # Bounded tool-calling execution loop
│       ├── agents/
│       │   ├── __init__.py
│       │   ├── orchestrator.py   # Understanding, planning, delegation, replanning
│       │   ├── worker.py         # Generic task implementation worker
│       │   └── reviewer.py       # Task-level & final acceptance review
│       ├── prompts/
│       │   ├── orchestrator.py   # Versioned prompt templates
│       │   ├── worker.py
│       │   └── reviewer.py
│       ├── tools/
│       │   ├── __init__.py
│       │   ├── registry.py       # Tool schemas & role-based toolsets
│       │   ├── files.py          # read_file, write_file, edit_file, list_files, search_files
│       │   ├── shell.py          # execute_command (timeouts, cleanup, guardrails)
│       │   └── safety.py         # Path confinement, output truncation, command checks
│       ├── persistence/
│       │   ├── __init__.py
│       │   ├── store.py          # .agent/project.json, context.json, history.jsonl
│       │   └── telemetry.py      # Token usage, latency & tool-call logging
│       └── evals/
│           ├── __init__.py
│           ├── runner.py         # Regression & metrics evaluation runner
│           └── cases/            # Predefined eval tasks & fixtures
└── tests/                        # Pytest suite mirroring src/agent/
```

---

## 3. Code Cleanliness & Size Limits (Where applicable)

- **Keep files small**: Target **≤ 200 lines** per file (hard cap ~250 lines). If a module grows beyond this, split it by responsibility.
- **Keep functions small**: Target **≤ 40 lines** per function with a single clear purpose.
- **Avoid premature abstractions**: Prefer plain functions and simple dataclasses/Pydantic models over deep inheritance trees, factories, or generic `Manager`/`Service`/`Handler` wrappers.
- **Explicit dependencies**: Pass `config`, `LLMClient`, and `project_root` explicitly—no hidden module-level mutable state.
- **Strict typing**: Type-annotate all public functions and module boundaries. Use Pydantic models for all structured LLM outputs and persisted JSON files.
- **Clean boundaries**:
  - `ui.py` handles all Rich formatting; business logic modules must never `print()`.
  - `llm/genai.py` is the only file that imports `google.genai`. Everything else depends on `llm/base.py`.

---

## 4. Agent & Safety Rules

- **Enforce role toolsets** via `tools/registry.py`:
  - **Orchestrator**: read-only file tools (`read_file`, `list_files`, `search_files`) only. Never writes files.
  - **Worker**: full file toolset + `execute_command`. Always starts with a fresh context per task and a bounded max tool-call turn limit.
  - **Reviewer**: read-only file tools + `execute_command`. Never writes files.
- **All tools go through `tools/safety.py`**:
  - Confine all file operations to `project_root` (reject path traversal).
  - Exclude `.agent/` from `list_files` and `search_files`, and add `.agent/` to `.gitignore` when initializing project state.
  - Truncate large file reads and command outputs before returning them to the model.
  - Enforce hard timeouts with process-group cleanup and destructive-command guardrails in `execute_command`.
- **Version every prompt**: Each file in `prompts/` must export a `PROMPT_VERSION` constant (e.g., `"1.0"`) recorded in telemetry and evaluation runs.
- **Log telemetry early**: Record token usage, latency, and tool calls in `history.jsonl` via `persistence/telemetry.py` starting from Phase 1/2.

---

## 5. Testing & Verification

- Mirror `src/agent/` structure inside `tests/`.
- Keep unit tests fast, deterministic, and offline by mocking `LLMClient` (`llm/base.py`).
- Always test safety boundaries (path traversal, output truncation, command timeouts, retry limits, and state transitions).
- Run `pytest` after changes and verify the suite passes before finishing a task.
