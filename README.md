# Mini Agentic Coding Workflow

A minimal, custom-orchestrated coding assistant in Python using `google-genai`, Pydantic, Typer, and Rich.

## Current Capabilities (Phases 1–4)

Runs an **Orchestrator → Worker → Reviewer** workflow in an interactive terminal session:

- **Orchestrator**: Inspects the codebase read-only (`list_files`, `read_file`, `search_files`), generates a Pydantic-validated `Plan` with tasks, dependencies, and acceptance criteria, asks for clarification if ambiguous, and delegates tasks sequentially via a Python state machine.
- **Workers**: Execute one task at a time with a **fresh context per task**, using full file and shell tools (`read_file`, `write_file`, `edit_file`, `list_files`, `search_files`, `execute_command`).
- **Reviewer**: Independently verifies each task and performs a final acceptance review using read-only file tools + `execute_command`, returning Pydantic-validated `ReviewVerdict`s. Rejected tasks trigger Worker rework loops; rejected final reviews route back to the Orchestrator to plan targeted fix tasks under separate retry limits.
- **Live terminal feedback**: Displays the generated plan table, task dividers, streaming model thinking, progress spinner, tool calls/outcomes, and reviewer verdicts as they run.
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

## Testing

```bash
make test
```

## Roadmap Status

- [x] **Phase 1** — Foundation (CLI, `GenAIClient`, telemetry)
- [x] **Phase 2** — Code Execution (file/shell tools, safety guardrails, bounded tool loop, live thinking UI)
- [x] **Phase 3** — Orchestration (Orchestrator + fresh-context Workers)
- [x] **Phase 4** — Review & Verification (task-level and final Reviewer)
- [ ] **Phase 5** — Context & Persistence (`.agent/project.json`, `context.json`, follow-ups)
- [ ] **Phase 6** — Evaluation (metrics aggregation and regression suite)
