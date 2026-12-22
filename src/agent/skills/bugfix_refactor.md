# Bugfix & Refactor Checklist

- **Inspect all coupled files first**: Before editing, read every related file (e.g., HTML + CSS + JS, or module + tests) to verify the actual root cause rather than guessing from one file.
- **Targeted edits**: Prefer `edit_file` or `replace_lines` over rewriting large files from scratch with `write_file`.
- **Check every reported symptom**: Verify each bug reported by the user is addressed end-to-end (structure, styling, state, and event wiring), not just partially.
- **Preserve working behavior**: Keep existing passing behavior and public interfaces intact, and re-run syntax checks or tests after changes.
