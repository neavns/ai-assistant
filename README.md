# Mini Agentic Coding Workflow

A minimal, custom-orchestrated coding assistant in Python using `google-genai`, Pydantic, Typer, and Rich.

# Evaluation dashboard

[https://neavns.github.io/ai-assistant/](https://neavns.github.io/ai-assistant/)

## Current Capabilities (Phases 1–6)

Runs an **Orchestrator → Worker → Reviewer** workflow with persistent project context, local or cloud models, and an automated evaluation suite:

- **Orchestrator**: Triages intent (`proceed` / `reply_only` / `cancel` and `new_task` vs `follow_up`), inspects the codebase read-only, generates a Pydantic-validated `Plan` (with 1-shot plan repair on invalid dependencies), asks for clarification when ambiguous, and delegates tasks sequentially via a Python state machine.
- **Workers**: Execute one task at a time with a **fresh context per task**, using full file and shell tools (`read_file`, `write_file`, `edit_file`, `list_files`, `search_files`, `execute_command`), turn-budget warnings, and repeat-call detection.
- **Reviewer**: Independently verifies each task and performs a final acceptance review using read-only file tools + `execute_command`, returning Pydantic-validated `ReviewVerdict`s. Rejected tasks trigger Worker rework loops; rejected final reviews route back to the Orchestrator to plan targeted fix tasks under separate retry limits.
- **Persistent project context**: Automatically saves and reloads `.agent/project.json`, `.agent/context.json`, and structured `workflow_run` history in `.agent/history.jsonl` so follow-up sessions continue seamlessly (reset with `--new` or `/clear`).
- **Model backends**: Supports Google GenAI (`AGENT_PROVIDER=genai`) and generic local/self-hosted HTTP chat-completions servers (`AGENT_PROVIDER=local`, `AGENT_BASE_URL=...`) with streaming thoughts, tool calling, and cost estimation.
- **Evaluation & metrics**: Predefined deterministic coding eval cases (`make eval`), runtime metrics aggregation from `history.jsonl` (`make metrics`), prompt/model version tracking, and baseline diffing (`agent-eval compare`).
- **Safety boundaries**: Confines file access to the target project root, excludes `.agent/` and `.git/`, truncates large outputs, enforces shell timeouts with process-group cleanup, and blocks destructive commands (`rm -rf /`, `git push`, `sudo`, etc.).
- **Telemetry**: Logs token usage, latency, and tool calls to `.agent/history.jsonl` and automatically adds `.agent/` to `.gitignore`.

## Quick Start

```bash
# 1. Create .venv (Python 3.13) and install dependencies
make setup

# 2. Add your API key to .env
# GEMINI_API_KEY=your-key
# AGENT_MODEL=gemini-2.5-flash

# 3. Start the interactive CLI
make run
# Or target another directory:
make run PROJECT=./my-project
```

Interactive commands: `/clear` (reset conversation), `/exit` (quit).

## Testing & Evaluation

```bash
# Unit tests (offline, mocked LLMClient)
make test

# Aggregate runtime metrics from .agent/history.jsonl
make metrics PROJECT=./my-project

# Run predefined coding eval cases (saves JSON report to .eval_results/)
make eval
# Or compare a local model against a saved baseline:
make eval ARGS="--provider local --model qwen3:14b --baseline .eval_results/<baseline>.json"
```

## Roadmap Status

- [x] **Phase 1** — Foundation (CLI, `GenAIClient`, telemetry)
- [x] **Phase 2** — Code Execution (file/shell tools, safety guardrails, bounded tool loop, live thinking UI)
- [x] **Phase 3** — Orchestration (Orchestrator + fresh-context Workers)
- [x] **Phase 4** — Review & Verification (task-level and final Reviewer)
- [x] **Phase 5** — Context & Persistence (`.agent/project.json`, `context.json`, follow-ups)
- [x] **Phase 6** — Evaluation (metrics aggregation, deterministic regression suite, baseline comparison)
