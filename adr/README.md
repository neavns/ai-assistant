# Architecture Decision Records (ADRs)

Short records of major architectural decisions made for this coding assistant harness.

| ID | Title | Status | Date |
| --- | --- | --- | --- |
| [0001](./0001-flat-agent-storage-over-vector-store.md) | Flat `.agent/` Storage Instead of a Vector Store | Accepted | 2026-12-21 |
| [0002](./0002-two-stage-threshold-compaction.md) | Two-Stage Threshold-Based Context Compaction | Accepted | 2026-12-21 |
| [0003](./0003-persist-thoughts-verbatim-exclude-from-prompts.md) | Persist Raw Model Thoughts Verbatim, Exclude from Prompts | Accepted | 2026-12-21 |
| [0004](./0004-action-ledger-and-state-hash-loop-detection.md) | Action Ledger with Content-Hash Oscillation Detection | Accepted | 2026-12-21 |
| [0005](./0005-auto-resume-active-session-and-unfinished-plan.md) | Auto-Resume Single Active Session & Unfinished Plan State | Accepted | 2026-12-21 |
| [0006](./0006-contract-first-planning-and-ondemand-skills.md) | Contract-First Planning, On-Demand Skills & Cross-File Web Verification | Accepted | 2026-12-22 |

## Format

Each ADR briefly captures **Context**, **Decision**, **Alternatives Considered**, and **Consequences** so future changes stay aligned with the harness's minimal design principles.
