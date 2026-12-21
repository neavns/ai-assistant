# ADR-0005: Auto-Resume Single Active Session & Unfinished Plan State

- **Status**: Accepted
- **Date**: 2026-12-21

## Context

When a multi-task workflow fails mid-plan and the user types `"continue"`, the agent frequently loses track of prior progress because:
- `cli.py` ignores failed runs when updating `prior_summaries`.
- `context.json` drops the active `Plan`, remaining unexecuted tasks, acceptance criteria, and full failure details.
- Restarting the CLI loses all in-memory session state.

At the same time, building a full multi-session management UI (`/sessions`, `/resume <id>`, deletion/renaming) adds unnecessary complexity at this stage.

## Decision

Maintain **one active session per project**, referenced by `active_session_id` in `.agent/context.json`, and persist structured `unfinished_run` state (active plan, completed task IDs/summaries, failed task ID + full failure reason, pending task IDs, and recent Action Ledger summary) whenever a workflow stops before `COMPLETED`:
- On CLI startup (unless `--new` is passed), automatically resume the active session and display a concise status line if unfinished work exists.
- `/new` or `/clear` starts a fresh `active_session_id` and clears `context.json`, while leaving previous `.agent/sessions/<old_id>.jsonl` files archived on disk.
- Frame `unfinished_run` strictly as **advisory historical context** unless the user's request continues it; clear it once a new plan starts or completes; always verify actual files on disk so manual user edits are respected.

## Alternatives Considered

- **Explicit `/resume <id>` session picker now**: Extra CLI surface area without immediate need; easy to add later on top of `.agent/sessions/*.jsonl`.
- **Re-injecting full verbatim `.jsonl` on startup**: Slows startup and floods context windows with stale tool output.
- **Forcing automatic continuation of failed plans**: Risks clobbering manual fixes or hijacking a user who decided to pivot to a different task.

## Consequences

- Directly fixes `"continue"` confusion both within a session and across terminal restarts.
- Keeps CLI UX minimal and startup fast (reads only small `context.json`).
- Preserves full session archives in `.agent/sessions/` for future analysis or an optional `/resume` command later.
