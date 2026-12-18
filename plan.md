# Mini Agentic Coding Workflow

## 1. Project Overview

### Objective

Build a minimal, autonomous, multi-agent coding assistant that takes natural-language requests from a user, translates them into actionable tasks, implements the requested changes and verifies the results.

The system should also maintain project context, allowing users to make follow-up requests without having to repeat previous instructions.

### Core principles

- Minimal architecture and dependencies.
- Custom orchestration rather than an off-the-shelf agent framework.
- Autonomous execution with controlled feedback loops.
- Persistent project and conversation context.
- Evidence-based code verification.
- Continuous evaluation to identify regressions and model drift.

### Initial scope

Coding tasks only.

Examples:

- Building applications from scratch.
- Implementing new features.
- Modifying existing functionality.
- Refactoring code.
- Fixing bugs.
- Writing and executing tests.

---

## 2. Technology Stack

| Component          | Technology                   |
| ------------------ | ---------------------------- |
| Language           | Python                       |
| LLM                | Google's Neon model          |
| LLM SDK            | google-genai                 |
| Schemas            | Pydantic                     |
| Terminal interface | Typer + Rich                 |
| Orchestration      | Custom Python implementation |
| Persistence        | JSON initially, SQLite later |
| File operations    | Python standard library      |
| Command execution  | Python subprocess            |
| Testing            | Pytest                       |
| Evaluation         | Custom evaluation runner     |

### Architectural decisions

- No LangGraph, CrewAI, AutoGen or Google ADK initially.
- No MCP integration initially.
- No separate backend or frontend.
- No unnecessary abstraction layers.
- Keep the model integration behind a small interface to allow future model comparisons.

---

## 3. System Architecture

The system consists of four primary components:

1. Terminal UI
2. Orchestrator
3. Worker subagents
4. Reviewer

Additional supporting components:

5. Project state management
6. Evaluation system

### High-level workflow

```text
                ┌──────────────────────┐
                │      Terminal UI     │
                └──────────┬───────────┘
                           │
                           ▼
                ┌──────────────────────┐
                │     Orchestrator     │◄──────┐
                │                      │       │
                │  Intent recognition  │       │
                │  Context retrieval   │       │
                │  Planning            │       │
                │  Delegation          │       │
                │  Coordination        │       │
                └──────────┬───────────┘       │
                           │                   │
                           ▼                   │
                ┌──────────────────────┐       │
                │    Worker Subagent   │       │
                │                      │       │
                │  Read / Write files  │       │
                │  Execute commands    │       │
                │  Implement changes   │       │
                └──────────┬───────────┘       │
                           │                   │
                           ▼                   │
                ┌──────────────────────┐       │
                │       Reviewer       │───────┘
                │                      │
                │  Code review         │
                │  Test verification   │
                │  Task approval       │
                │  Final verification  │
                └──────────┬───────────┘
                           │
                           ▼
                ┌──────────────────────┐
                │    Project State     │
                │                      │
                │  Context             │
                │  Execution history   │
                │  Acceptance criteria │
                └──────────────────────┘

                ┌──────────────────────┐
                │     Evaluation       │
                │                      │
                │  Runtime metrics     │
                │  Regression tests    │
                │  Model performance   │
                └──────────────────────┘
```

The Python application owns the execution lifecycle. The LLM makes decisions within the workflow but does not control the overall state machine.

---

## 4. Component Responsibilities

### 4.1 Terminal UI

A simple interactive terminal interface.

Responsibilities:

- Accept user requests.
- Display execution progress.
- Display generated plans.
- Display agent activity.
- Display reviewer feedback.
- Report completion or failure.
- Support follow-up requests.

Potential commands:

```bash
agent
agent --project ./my-project
agent --new
agent --help
```

The interface should support a persistent interactive session rather than requiring a new command for every request.

### 4.2 Orchestrator

The central coordinator and decision-maker.

Responsibilities:

| Responsibility     | Description                                        |
| ------------------ | -------------------------------------------------- |
| Intent recognition | Understand the user's request                      |
| Context retrieval  | Retrieve relevant project and conversation context |
| Planning           | Break the request into actionable tasks            |
| Delegation         | Assign tasks to worker agents                      |
| Coordination       | Track task dependencies and progress               |
| Integration        | Ensure completed tasks work together               |
| Completion         | Determine when acceptance criteria are satisfied   |

The orchestrator should produce structured output validated via Pydantic schemas using `google-genai`'s native structured output support.

Example:

```json
{
  "objective": "Build a todo application",
  "acceptance_criteria": [
    "Users can create tasks",
    "Users can edit tasks",
    "Users can delete tasks",
    "Users can complete tasks",
    "Tasks persist across page reloads"
  ],
  "tasks": [
    {
      "id": "T1",
      "description": "Set up React application",
      "dependencies": []
    },
    {
      "id": "T2",
      "description": "Implement task persistence",
      "dependencies": ["T1"]
    },
    {
      "id": "T3",
      "description": "Implement the todo interface",
      "dependencies": ["T1"]
    },
    {
      "id": "T4",
      "description": "Implement todo interactions",
      "dependencies": ["T2", "T3"]
    }
  ]
}
```

The orchestrator should not implement tasks or modify files itself. Its primary responsibility is coordinating execution. However, it should have read-only codebase inspection access (`list_files`, `read_file`, `search_files`, or a fresh project tree summary) during `UNDERSTANDING` and `PLANNING` so plans reflect the actual repository state rather than relying solely on a potentially stale `context.json`.

### 4.3 Worker Subagents

Generic workers responsible for implementing individual tasks.

Initially, all workers share the same implementation and underlying model but receive different task instructions and context.

Each worker receives:

- Task description.
- Relevant project context.
- Acceptance criteria.
- Dependencies.
- Available tools.
- Previous reviewer feedback, if applicable.

#### Initial toolset

| Tool              | Responsibility                                   |
| ----------------- | ------------------------------------------------ |
| `read_file`       | Read existing files                              |
| `write_file`      | Create new files or overwrite small files        |
| `edit_file`       | Apply targeted search-and-replace edits          |
| `list_files`      | Explore the project directory structure          |
| `search_files`    | Search project files by text or regex            |
| `execute_command` | Execute shell commands, tests and builds         |

Additional tools can be introduced when necessary.

#### Context and iteration budgets

- Enforce a configurable maximum number of tool-calling turns per worker task to prevent infinite loops.
- Start each worker with a fresh context containing only the task description, relevant project context, acceptance criteria, and concise summaries of completed dependency tasks rather than full raw histories from previous tasks.

#### Execution strategy

Start with sequential task execution.

Avoid parallel execution initially because of:

- Concurrent file modifications.
- Merge conflicts.
- Task dependencies.
- Inconsistent implementation assumptions.

Parallel execution can be introduced later for independent tasks.

### 4.4 Reviewer

An independent reviewer responsible for validating worker outputs.

Two review stages:

**Task-level review**

After every worker completes a task:

1. Inspect implementation.
2. Verify task requirements.
3. Identify potential bugs.
4. Check consistency with existing architecture.
5. Verify relevant tests.

Example response:

```json
{
  "approved": false,
  "issues": [
    {
      "severity": "high",
      "description": "Tasks are not persisted across reloads."
    }
  ],
  "suggested_actions": ["Implement local storage persistence."]
}
```

Rejected tasks are returned to the worker with feedback.

Introduce a configurable retry limit, initially two attempts.

**Final review**

Once all tasks are complete:

1. Retrieve original user request.
2. Retrieve acceptance criteria.
3. Inspect completed implementation.
4. Run relevant tests and builds.
5. Verify each acceptance criterion.
6. Produce a final approval or rejection.

The reviewer should not modify code directly. It should have read-only file tools (`read_file`, `list_files`, `search_files`) plus `execute_command` (for running tests and builds), produce Pydantic-validated structured verdicts, report issues and request corrections from workers.

### 4.5 Safety and Execution Boundaries

Because agents can write files and execute shell commands, enforce baseline guardrails from the start:

- **Path confinement**: Restrict all file read, write, edit and search operations to the target project root (reject path traversal outside the project).
- **Command timeouts**: Apply a hard timeout to `execute_command` with clean process-group termination so hung commands (e.g., dev servers or watch modes) cannot stall execution.
- **Output truncation**: Cap stdout/stderr and file read sizes before returning tool results to the model to prevent context overflow.
- **Command guardrails**: Block or require explicit user confirmation for destructive or external-impact commands (e.g., `rm -rf`, `git push`).

---

## 5. Execution Lifecycle

The workflow should follow an explicitly controlled state machine.

Suggested states:

```text
IDLE
  |
  ▼
UNDERSTANDING ◄────────────────────────────┐
  |                                        │
  ├── AMBIGUOUS ──► NEEDS_CLARIFICATION ───┘
  |
  ▼
PLANNING ◄─────────────────────────────┐
  |                                    │
  ▼                                    │
EXECUTING                              │
  |                                    │
  ▼                                    │
TASK_REVIEW                            │
  |                                    │
  ├── REJECTED ──► REWORK              │
  |                   |                │
  |                   └──► TASK_REVIEW │
  |                                    │
  ▼                                    │
NEXT_TASK                              │
  |                                    │
  ▼                                    │
FINAL_REVIEW                           │
  |                                    │
  ├── REJECTED (create fix tasks) ─────┘
  |
  ▼
COMPLETED
```

Paused state:

- `NEEDS_CLARIFICATION` (waits for user input, then resumes at `UNDERSTANDING` or `PLANNING`).

Additional terminal states:

- `FAILED`
- `CANCELLED`

The state machine should enforce separate retry limits for task-level rework and final-review replanning, track progress and prevent uncontrolled agent execution.

---

## 6. Project Context and Persistence

A fundamental requirement is the ability to understand follow-up requests.

Example:

1. User: "Build me a todo application."
2. Agent implements the application.
3. User: "Let's change the design slightly."
4. Agent understands that the request refers to the existing application.

Rather than relying exclusively on conversation history, maintain persistent project context.

### Initial directory structure

```text
project/
│
├── src/
├── tests/
├── package.json
│
└── .agent/
    ├── project.json
    ├── context.json
    └── history.jsonl
```

Ensure `.agent/` is added to `.gitignore` (when applicable) and excluded from `list_files` and `search_files` so internal metadata does not pollute the repository or distract agents.

### project.json

Persistent project metadata.

```json
{
  "name": "todo-app",
  "description": "A simple React todo application",
  "tech_stack": ["React", "TypeScript"],
  "status": "completed"
}
```

### context.json

Current working context.

```json
{
  "objective": "Build a todo application",
  "architecture": "React frontend with local storage",
  "completed_features": [
    "Create tasks",
    "Edit tasks",
    "Delete tasks",
    "Complete tasks"
  ],
  "outstanding_issues": [],
  "recent_changes": ["Implemented task persistence", "Added task filtering"]
}
```

### history.jsonl

Append-only execution history.

Record:

- User requests.
- Generated plans.
- Task execution results.
- Reviewer feedback.
- Final outcomes.
- Lightweight runtime telemetry (token usage, latency, tool calls), logged from early phases so debugging and later evaluation aggregation share the same source of truth.

### Follow-up request handling

When a new request arrives:

1. Retrieve project context.
2. Retrieve relevant conversation history.
3. Identify whether the request modifies an existing project or starts a new task.
4. Inspect the current codebase when necessary.
5. Generate an updated execution plan.
6. Execute changes against the existing project.

Start with JSON files. Introduce SQLite when persistence requirements become more complex.

---

## 7. Evaluation System

The evaluation system should operate independently of the main execution workflow.

Its purpose is to measure execution quality, identify regressions and monitor model performance.

### 7.1 Runtime evaluation

Collect metrics for every workflow execution.

| Metric                | Description                                |
| --------------------- | ------------------------------------------ |
| Task completion       | Percentage of successfully completed tasks |
| Acceptance criteria   | Percentage of satisfied requirements       |
| Review rejection rate | Frequency of reviewer rejections           |
| Retry count           | Number of correction attempts              |
| Test success          | Test execution results                     |
| Token consumption     | Input/output token usage                   |
| Execution time        | Total workflow duration                    |

### 7.2 Regression evaluation

Maintain a collection of predefined coding tasks with expected outcomes.

Example test cases:

| Test case                    | Expected outcome                 |
| ---------------------------- | -------------------------------- |
| Create a React todo app      | Functional application           |
| Modify an existing component | Existing functionality preserved |
| Fix a failing test           | Test passes                      |
| Refactor a function          | Original behaviour preserved     |
| Implement a new feature      | Acceptance criteria satisfied    |

Run these evaluations whenever changes are made to:

- System prompts.
- Agent instructions.
- Orchestration logic.
- Model configuration.
- Tool implementations.

### 7.3 Model and prompt tracking

Record configuration information for every evaluation.

```json
{
  "model": "google-neon",
  "model_version": "recorded-version",
  "orchestrator_prompt_version": "1.0",
  "worker_prompt_version": "1.0",
  "reviewer_prompt_version": "1.0",
  "evaluation_score": 0.92
}
```

The exact model identifier and version should reflect the actual API configuration.

### 7.4 Evaluation principles

- Prefer deterministic tests wherever possible.
- Use LLM-based evaluations for qualitative aspects.
- Track performance across multiple runs.
- Compare results against previous baselines.
- Separate model changes from prompt and orchestration changes.

---

## 8. Development Roadmap

Build incrementally, ensuring every phase produces a functional system.

### Phase 1 — Foundation

**Objective:** Establish the basic application and LLM integration.

Tasks:

- Set up Python project.
- Configure Google GenAI SDK.
- Implement model client.
- Create basic terminal interface.
- Send prompts to Neon.
- Display responses.
- Log basic request telemetry (token usage and latency).

Deliverable: A working terminal application that communicates with the model.

### Phase 2 — Code Execution

**Objective:** Allow the model to interact with a project.

Tasks:

- Implement file-reading tool (`read_file`).
- Implement file-writing and targeted editing tools (`write_file`, `edit_file`).
- Implement directory exploration and search tools (`list_files`, `search_files`).
- Implement command execution (`execute_command`) with timeouts, process-group cleanup and destructive-command guardrails.
- Enforce project-root path confinement and tool output truncation.
- Introduce a basic tool-calling loop with a configurable max-iteration limit.
- Add execution error handling.

Deliverable: The model can create and modify files and execute commands.

### Phase 3 — Orchestration

**Objective:** Introduce task decomposition and delegation.

Tasks:

- Implement orchestrator with read-only codebase inspection.
- Implement Pydantic-validated structured planning output.
- Define task schemas.
- Implement task dependency tracking.
- Implement generic worker with fresh per-task context.
- Introduce sequential task execution.

Deliverable: The system can break down a request and delegate implementation tasks.

### Phase 4 — Review and Verification

**Objective:** Introduce autonomous quality control.

Tasks:

- Implement task-level reviewer with read-only file tools and command execution.
- Define Pydantic-validated structured review responses.
- Implement approval/rejection logic.
- Introduce worker correction loops.
- Implement separate retry limits for task rework and final-review replanning.
- Implement final acceptance review (routing rejections back to the orchestrator for targeted fix tasks).

Deliverable: The system can autonomously implement, review and correct its work.

### Phase 5 — Context and Persistence

**Objective:** Support ongoing conversations and project modifications.

Tasks:

- Introduce project metadata.
- Implement context persistence.
- Implement execution history.
- Introduce intent recognition for follow-up requests.
- Implement existing-project inspection.
- Support continuation of previous tasks.

Deliverable: The system understands project context and can handle follow-up requests.

### Phase 6 — Evaluation

**Objective:** Measure system quality and identify regressions.

Tasks:

- Build runtime metrics aggregation on top of the telemetry logged in `history.jsonl`.
- Introduce evaluation dataset.
- Create predefined coding tasks.
- Implement automated test execution.
- Track model and prompt versions.
- Generate evaluation reports.
- Compare evaluation results against previous baselines.

Deliverable: An automated evaluation system capable of measuring execution quality and detecting regressions.

---

## 9. Initial Non-Goals

To keep the project focused, the following are explicitly out of scope initially:

- GUI or web interface.
- Multiple specialised agent implementations.
- Parallel worker execution.
- Multi-model orchestration.
- MCP integrations.
- Vector databases and RAG.
- Complex memory systems.
- Cloud deployment.
- Distributed execution.
- Human approval workflows beyond clarification and safety boundaries.

These can be considered once the initial workflow is functional.

---

## 10. Definition of Done

The initial project can be considered complete when it can:

1. Accept a natural-language coding request through a terminal interface.
2. Understand the request and generate acceptance criteria.
3. Break the request into actionable tasks.
4. Delegate tasks to worker agents.
5. Allow workers to inspect, create and modify files.
6. Execute relevant commands and tests.
7. Review each worker's output.
8. Request corrections when necessary.
9. Perform a final review against the original acceptance criteria.
10. Persist project context and execution history.
11. Understand and execute follow-up requests against an existing project.
12. Run automated evaluations and track execution quality.

**The ultimate goal:** A small, autonomous coding assistant capable of taking a project from an initial idea through implementation and verification, while maintaining enough context to continue developing it through subsequent conversations.
