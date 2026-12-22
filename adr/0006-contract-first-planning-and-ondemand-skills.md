# ADR-0006: Contract-First Planning, On-Demand Skills & Cross-File Web Verification

- **Status**: Accepted
- **Date**: 2026-12-22

## Context

Real-world runs with small local models (4B–9B) on short prompts (e.g., `"create a minesweeper clone"`) exposed three repeatable failure modes:
1. **Underspecified plans**: Small models do not implicitly expand a 5-word prompt into a complete interaction spec (e.g., forgetting cell click/reveal handlers while implementing board generation).
2. **Cross-file contract drift**: Isolated fresh-context Workers guessed mismatched DOM IDs, CSS selectors, and class names across `index.html`, `style.css`, and `script.js` (`#game-board` vs `#game-board-container`, `#game-container` vs `.game-container`).
3. **Syntax-only verification blind spot**: `node --check` passes even when selectors don't match HTML or buttons have no event listeners.

At the same time, adding more specialized agents, heavy MCP servers, or giant always-on system prompts degrades tool selection and context efficiency on 4B–9B models.

## Decision

Introduce three lightweight, zero-dependency harness upgrades:
1. **Contract-First Planning**: Extend `Plan` with an optional `shared_contract: list[str]` field capturing exact shared filenames, DOM IDs, CSS classes, function signatures, and core user interactions. Pin `shared_contract` into every Worker and Reviewer prompt.
2. **On-Demand Skills (`src/agent/skills/*.md` + `core/skills.py`)**: Load 1–2 short (~15–20 line) domain checklists matched deterministically by repo files and request keywords (no extra LLM call), keeping prompts lean while giving small models concrete checklists.
3. **Deterministic Cross-File Web Contract Verifier (`tools/web_verify.py`)**: Use Python stdlib `html.parser` + regex inside `run_auto_verify` to detect broken `<script>`/`<link>` paths, JS/CSS `#id` references missing from HTML (with `.class` typo hints), and unwired `<button>`/`<select>` controls in <5ms.

## Alternatives Considered

- **Adding specialized Frontend / CSS / QA subagents**: Increases handoffs and context loss on 4B–9B models.
- **Bundling Playwright/headless Chromium as a core dependency**: Violates the minimal-dependency principle (`agents.md`); static cross-file checks catch most structural bugs instantly with zero setup, and a browser verifier can be layered on optionally later.
- **Stuffing all domain rules into `WORKER_SYSTEM_PROMPT`**: Bloats every prompt with irrelevant rules and dilutes instruction following.

## Consequences

- Short user prompts expand into concrete, cross-file-consistent specs without extra LLM calls.
- Workers and Reviewers share an explicit source of truth for IDs, classes, and interactions.
- Deterministic verification catches cross-file UI wiring bugs before Reviewer approval, with zero new package dependencies.
