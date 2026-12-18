# Mini Agentic Coding Workflow

A minimal, custom-orchestrated coding assistant in Python using `google-genai`, Pydantic, Typer, and Rich.

## Current Capabilities (Phases 1 & 2)

Currently runs as a **single tool-enabled coding agent** in an interactive terminal session:

- **Direct file & shell tools**: `read_file`, `write_file`, `edit_file`, `list_files`, `search_files`, and `execute_command`.
- **Live terminal feedback**: Streams model thinking, displays a progress spinner, and prints tool calls and outcomes as they run.
- **Safety boundaries**: Confines file access to the target project root, excludes `.agent/` and `.git/`, truncates large outputs, enforces shell timeouts with process-group cleanup, and blocks destructive commands (`rm -rf /`, `git push`, `sudo`, etc.).
- **Bounded execution**: Runs a Python-controlled tool-calling loop with a configurable turn cap (`max_tool_turns`).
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
- [ ] **Phase 3** — Orchestration (Orchestrator + fresh-context Workers)
- [ ] **Phase 4** — Review & Verification (task-level and final Reviewer)
- [ ] **Phase 5** — Context & Persistence (`.agent/project.json`, `context.json`, follow-ups)
- [ ] **Phase 6** — Evaluation (metrics aggregation and regression suite)
