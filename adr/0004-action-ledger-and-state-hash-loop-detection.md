# ADR-0004: Action Ledger with Content-Hash Oscillation Detection

- **Status**: Accepted
- **Date**: 2026-12-21

## Context

`core/loop.py` currently only detects exact `(tool_name, args_json)` repeats (`A→A` or `A→B→A→B`). In practice, coding agents—especially smaller local models—enter subtler loops:
- **Do → Undo → Redo oscillation**: Applying an edit, failing tests, reverting via a different tool (`replace_lines` vs. `edit_file`), and re-applying the same change.
- **Edit thrashing**: Repeatedly editing while triggering the exact same failing test output.
- **Post-compaction amnesia**: Retrying an approach that failed earlier once old turns are compacted.

## Decision

Introduce a deterministic `ActionLedger` (`core/actions.py`) owned by Python:
- Record each tool call's `turn`, `tool`, `target`, `status`, and state hash.
- After every write/edit tool, compute `sha256` of the target file's bytes (tracking the initial pre-edit hash `H0` as well).
- After `execute_command`, record a normalized `(command, exit_code, stderr_tail_hash)` signature.
- Distinguish **legitimate single reverts** (`H0 → H1 → H0`, such as removing temporary debug prints) from **true oscillation** (`H0 → H1 → H0 → H1`, revisiting a non-initial state, or reverting while the same command error repeats).
- Apply graduated intervention: inject a targeted warning on the first cycle/thrash, and abort the loop cleanly on repeat so `orchestrator.py`'s snapshot rollback and fresh retry can recover.
- Pin a compact summary of the Action Ledger into Stage 2 compaction checkpoints and `unfinished_run` state.

## Alternatives Considered

- **LLM-based loop detector**: Adds extra latency/cost and is unreliable on the exact models prone to looping.
- **Strict abort on any hash revisit**: Causes false positives on legitimate debugging reverts (`H0 → H1 → H0`).
- **Expanding exact-signature matching only**: Still blind to semantic reverts performed with different tools or slightly different line ranges.

## Consequences

- Deterministic, microsecond-overhead detection of do→undo→redo cycles using only Python's `hashlib`.
- Prevents post-compaction amnesia by carrying a tiny, accurate ledger of tried actions forward.
- Moves loop-detection logic out of `core/loop.py`, keeping `loop.py` closer to the file-size target in `agents.md`.
