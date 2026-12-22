# Python Module & CLI Checklist

- **Clean interfaces**: Match exact module paths, function signatures, return types, and CLI flags required by the plan and existing callers.
- **Edge cases**: Handle empty inputs, invalid arguments, missing files, and boundary conditions explicitly rather than failing with raw `TypeError`/`KeyError`.
- **Standard library first**: Prefer Python's standard library over introducing unnecessary external dependencies.
- **Deterministic verification**: Write or update focused, offline `pytest` tests covering happy paths and edge cases, and run `pytest` after edits to confirm everything passes.
