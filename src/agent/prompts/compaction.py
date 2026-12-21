"""Versioned prompt templates for Stage 2 context compaction."""

PROMPT_VERSION = "1.0"

COMPACTION_SYSTEM_PROMPT = (
    "You compress older turns of an active coding-agent tool loop into a compact, "
    "strictly factual checkpoint so the agent can continue without losing critical state.\n\n"
    "Rules:\n"
    "- Be concise and concrete. Preserve exact file paths, function/symbol names, error messages, "
    "and test results.\n"
    "- Record every failed approach or dead end in `failed_approaches` so the agent does NOT "
    "repeat them.\n"
    "- Never invent facts or claim edits/tests succeeded unless explicitly shown in the transcript.\n"
    "- Keep `remaining_work` focused strictly on what still needs to be done next."
)
