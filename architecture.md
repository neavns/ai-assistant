# System Architecture Diagrams (`architecture.md`)

Living visual reference of how the coding assistant's agents, safety/verification layers, tool loop, model routing, and `.agent/` persistence connect. Keep these diagrams updated as the harness evolves.

---

## 1. High-Level Agent & Subsystem Architecture

Python owns the control flow (`state.py`, `loop.py`, `orchestrator.py`). Each agent receives an explicit role-scoped toolset and an independently routable LLM client.

```mermaid
flowchart TD
    User["User (Terminal)"] <--> CLI["CLI & Rich UI\n(cli.py · ui.py)"]

    CLI --> Orch["Orchestrator Agent\n(orchestrator.py · planner.py)"]
    Skills["On-Demand Skills\n(core/skills.py · skills/*.md)"] -.->|"1-2 matched checklists"| Orch
    Skills -.->|"1-2 matched checklists"| Worker

    subgraph OrchBox["Orchestrator (Read-Only)"]
        Orch --> Intent["Intent Triage\n(proceed / reply_only / cancel)"]
        Intent --> Inspect["Read-Only Inspection\n(repo map + list/read/search)"]
        Inspect --> PlanGen["Structured Plan + Shared Contract\n(Pydantic Plan · 1-shot repair)"]
    end

    PlanGen --> SM["Python State Machine\n(core/state.py)"]

    SM -->|"1 task at a time\n(fresh context + contract)"| Worker["Worker Agent\n(worker.py · core/loop.py)"]
    Snap["Workspace Snapshot\n(tools/snapshot.py)"] <-->|"pre-task capture /\nrollback on abort"| Worker

    subgraph WorkerBox["Worker (Read + Write + Shell)"]
        Worker --> FileTools["File Tools\n(read/write/edit/replace_lines/list/search)"]
        Worker --> ShellTool["Shell Tool\n(execute_command + timeout/blocklist)"]
        FileTools --> Safety["Safety & Instant Syntax Check\n(tools/safety.py · tools/verify.py)"]
        ShellTool --> Safety
    end

    Worker -->|"TaskResult + diff"| AutoVerify["Deterministic Auto-Verify\n(syntax · web_verify · pytest/npm)"]
    Snap -->|"unified diff"| AutoVerify
    AutoVerify --> Reviewer["Reviewer Agent\n(reviewer.py)"]

    subgraph ReviewBox["Reviewer (Read-Only + Shell)"]
        Reviewer --> FastPath["1-Shot Diff Verdict\n(when diff not truncated)"]
        Reviewer --> Fallback["Tool-Loop Inspect Fallback\n(when diff truncated)"]
        FastPath --> Verdict["Pydantic ReviewVerdict"]
        Fallback --> Verdict
    end

    Verdict -->|"Rejected (task)"| SM
    Verdict -->|"Rejected (final) -> fix plan"| PlanGen
    Verdict -->|"Approved"| CLI

    subgraph Models["Per-Role Model Router (llm/factory.py)"]
        Router["RoleClients\n(Orchestrator · Worker · Reviewer · Compaction)"]
        Router --> GenAI["GenAIClient\n(google-genai)"]
        Router --> LocalHTTP["HTTPLLMClient\n(Ollama / LM Studio / llama.cpp)"]
    end

    Orch -.-> Router
    Worker -.-> Router
    Reviewer -.-> Router

    subgraph Storage[".agent/ Persistence"]
        ProjectJSON["project.json\n(metadata)"]
        ContextJSON["context.json\n(working summary + unfinished_run)"]
        HistoryJSONL["history.jsonl\n(telemetry & eval metrics)"]
        SessionsJSONL["sessions/{id}.jsonl\n(verbatim turns & raw thoughts)"]
    end

    CLI <--> ContextJSON
    Orch <--> Storage
    Worker --> HistoryJSONL
    Worker --> SessionsJSONL
    Reviewer --> HistoryJSONL
    Reviewer --> SessionsJSONL
```

---

## 2. End-to-End Request & Agent Handoff Sequence

How a single user request (or `"continue"` after a failed run) flows between agents, deterministic checks, and `.agent/` persistence.

```mermaid
sequenceDiagram
    actor User
    participant CLI as CLI / UI
    participant Store as ProjectStore & Transcript
    participant Orch as Orchestrator
    participant Worker as Worker (Fresh Context)
    participant Verify as Snapshot & Auto-Verify
    participant Rev as Reviewer

    User->>CLI: Prompt (e.g. "create minesweeper" or "continue")
    CLI->>Store: Load active session + context brief (incl. unfinished_run)
    CLI->>Orch: run(user_request, prior_summaries)
    Orch->>Store: Log verbatim user_message
    Orch->>Orch: Build zero-LLM repo map + select on-demand Skills
    Orch->>Orch: classify_intent() -> proceed (new_task / follow_up)

    alt Repo is non-empty
        Orch->>Orch: inspect_codebase() [read-only tool loop]
    end

    Orch->>Orch: create_plan() -> Plan (tasks + acceptance_criteria + shared_contract)
    opt Plan needs clarification
        Orch->>CLI: Ask clarification question
        CLI->>User: Prompt answer
        User-->>CLI: Answer
        CLI-->>Orch: Clarification text -> re-plan
    end

    Orch->>Verify: Capture workflow-level snapshot
    loop For each ready task in dependency order
        Orch->>Verify: Capture per-task snapshot
        Orch->>Worker: execute_task(task, shared_contract, skills_brief)
        Worker->>Store: Log llm_turns (with raw thoughts), tool_results, actions
        Worker-->>Orch: TaskResult (summary, actions, context metrics)

        alt Worker aborted or exhausted turns
            Orch->>Verify: Restore per-task snapshot (clean rollback)
            Orch->>Worker: Fresh retry (up to task_retry_limit)
        end

        Orch->>Verify: Compute unified diff + run_auto_verify(syntax, web_verify, tests)
        Orch->>Rev: review_task(task, shared_contract, diff, verify_output)
        Rev-->>Orch: ReviewVerdict (approved / rejected + issues)

        opt Task rejected & retries remaining
            Orch->>Worker: Rework with reviewer feedback (preserves edits)
        end
    end

    alt Multi-task plan (not 1-task fast-path)
        Orch->>Verify: Cumulative workflow diff + run_auto_verify
        Orch->>Rev: review_final(user_request, plan, diff, verify_output)
        Rev-->>Orch: Final ReviewVerdict
        opt Final review rejected & retries remaining
            Orch->>Orch: create_fix_plan() -> F1, F2... (re-enter task loop)
        end
    end

    Orch->>Store: Persist workflow_run, context.json (or unfinished_run), assistant_message
    Orch-->>CLI: WorkflowResult
    CLI-->>User: Summary panel + token/context/cost metrics
```

---

## 3. Inside the Bounded Tool Loop (`core/loop.py`)

Every tool-using loop (Worker, Orchestrator inspect, Reviewer fallback) runs inside this Python-controlled loop with safety, loop/oscillation detection, and two-stage context compaction.

```mermaid
flowchart TD
    Start["Start Loop\n(fresh messages + ActionLedger + CompactionController)"] --> Turn["Turn t <= max_turns"]
    Turn --> CallLLM["client.generate(messages, tools)"]

    CallLLM -->|"RepetitionLoopError\n(thought repeat or > max_thought_chars)"| Recover{"Recoveries < 1?"}
    Recover -->|"Yes"| Nudge["Append system nudge"] --> Turn
    Recover -->|"No"| Abort["Return exhausted=True"]

    CallLLM -->|"LLMResponse"| Metrics["Measure Context Load\n(input_tokens / effective_window)"]
    Metrics --> LogDisk["Write Verbatim Turn to .agent/sessions/{id}.jsonl\n(includes raw thoughts — NEVER added to messages)"]
    LogDisk --> LogTel["Log llm_call + context_load_pct to history.jsonl"]
    LogTel --> AppendModel["Append model message\n(text + tool_calls only, NO thoughts)"]

    AppendModel --> HasTools{"Has tool_calls?"}
    HasTools -->|"No"| Done["Return LoopResult\n(with fallback summary if text empty)"]

    HasTools -->|"Yes"| PreHash["ActionLedger.capture_initial_state()\n(pre-edit sha256 H0)"]
    PreHash --> ExecTool["Execute Tools Sequentially\n(path confinement · timeouts · instant syntax check)"]
    ExecTool --> RecordAct["ActionLedger.record()"]

    subgraph Guards["Deterministic Loop & Thrash Guards (core/actions.py)"]
        RecordAct --> G1["Exact Repeat (A->A) / 2-Step Ping-Pong (A->B->A->B)"]
        RecordAct --> G2["File State Oscillation via sha256\n(allows 1x H0 revert; warns/aborts H0->H1->H0->H1)"]
        RecordAct --> G3["Command Error Thrash\n(exit_code!=0 or error markers 3x warn / 4x abort)"]
        RecordAct --> G4["Read-Only Stall (6x warn / 9x abort)\n& Full-File Rewrite Thrash (4x warn / 5x abort)"]
    end

    Guards --> ShouldAbort{"should_abort?"}
    ShouldAbort -->|"Yes"| Abort
    ShouldAbort -->|"No"| AppendRes["Append tool_results + optional warning/budget notice"]

    AppendRes --> CheckS1{"Context load >= 60%?"}
    CheckS1 -->|"No (preserve KV cache)"| Turn
    CheckS1 -->|"Yes"| Stage1["Stage 1 Micro-Prune (Zero-LLM)\nStub superseded reads & old bulky tool_results\n(NEVER mutates tool_calls / thought_signature)"]

    Stage1 --> CheckS2{"Still >= 75% &\ncooldown ok &\ncount < max?"}
    CheckS2 -->|"No"| Turn
    CheckS2 -->|"Yes"| Stage2["Stage 2 LLM Compaction\n(CompactionClient or active model)\nSplit on clean turn boundary -> CompactionCheckpoint\n+ pinned ActionLedger summary"]
    Stage2 --> Savings{"Saved >= 15%?"}
    Savings -->|"Yes"| Replace["Replace older turns with user checkpoint\nLog compaction to telemetry + transcript"] --> Turn
    Savings -->|"No (anti-thrash)"| DisableS2["Disable Stage 2 for this loop"] --> Turn
```

---

## 4. Workflow State Machine (`core/state.py`)

Explicit transitions enforced in Python—the LLM cannot jump states or bypass review/retry caps.

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> UNDERSTANDING: User request

    UNDERSTANDING --> COMPLETED: reply_only
    UNDERSTANDING --> CANCELLED: cancel
    UNDERSTANDING --> PLANNING: proceed

    PLANNING --> NEEDS_CLARIFICATION: Plan ambiguous
    NEEDS_CLARIFICATION --> UNDERSTANDING: User clarifies
    NEEDS_CLARIFICATION --> CANCELLED: User declines / EOF

    PLANNING --> COMPLETED: No tasks needed
    PLANNING --> FAILED: Invalid plan after repair
    PLANNING --> EXECUTING: Valid plan loaded

    EXECUTING --> REWORK: Worker aborted / exhausted (rollback + retry)
    EXECUTING --> FAILED: Worker exhausted & retries spent
    EXECUTING --> TASK_REVIEW: Worker finished task

    TASK_REVIEW --> REWORK: Rejected & retries remaining
    TASK_REVIEW --> FAILED: Rejected & retries spent (rollback)
    TASK_REVIEW --> NEXT_TASK: Approved (more tasks)
    TASK_REVIEW --> COMPLETED: Approved (1-task root fast-path)

    REWORK --> TASK_REVIEW: Rework finished
    REWORK --> FAILED: Rework aborted (rollback)

    NEXT_TASK --> EXECUTING: Next ready task
    NEXT_TASK --> FINAL_REVIEW: All tasks complete

    FINAL_REVIEW --> COMPLETED: Approved
    FINAL_REVIEW --> PLANNING: Rejected & final retries left (create fix plan)
    FINAL_REVIEW --> FAILED: Rejected & final retries spent

    COMPLETED --> [*]
    FAILED --> [*]
    CANCELLED --> [*]
```

---

## 5. `.agent/` Storage & Session Lifecycle

Clear split between **small startup state** (`context.json`), **lightweight telemetry** (`history.jsonl`), and **immutable verbatim logs** (`sessions/<id>.jsonl`).

```mermaid
flowchart LR
    subgraph Runtime["Active Run"]
        Startup["CLI Startup"]
        Loop["Agents & Tool Loop"]
        Finish["Workflow End"]
        Reset["/new or /clear or --new"]
    end

    subgraph AgentDir[".agent/ (auto-.gitignored)"]
        Proj["project.json\nname · tech_stack · status"]
        Ctx["context.json\nactive_session_id\ncompleted_features · recent_changes\nunfinished_run (plan + failed/pending tasks)"]
        Hist["history.jsonl\nllm_call · tool_call · compaction\nworkflow_run (metrics & evals)"]
        Sess["sessions/{session_id}.jsonl\nuser_message · assistant_message\nllm_turn (+ raw thoughts)\ntool_result · action · compaction"]
    end

    Startup -->|"reads (fast)"| Ctx
    Startup -->|"reads (fast)"| Proj
    Loop -->|"append-only"| Hist
    Loop -->|"append-only (write-only at runtime)"| Sess
    Finish -->|"updates summary / saves or clears unfinished_run"| Ctx
    Finish -->|"updates status"| Proj
    Finish -->|"appends workflow_run"| Hist
    Reset -->|"clears context.json + allocates new session_id\n(old session JSONL stays archived)"| Ctx
```
