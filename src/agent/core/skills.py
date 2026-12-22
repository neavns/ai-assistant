"""Lightweight, zero-LLM on-demand skill checklist loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

SKILLS_DIR = Path(__file__).resolve().parents[1] / "skills"
MAX_SELECTED_SKILLS = 2

_WEB_KEYWORDS = (
    "html",
    "css",
    "javascript",
    "js",
    "web",
    "browser",
    "frontend",
    "ui",
    "theme",
    "dark mode",
    "light mode",
    "game",
    "minesweeper",
    "todo",
    "calculator",
    "snake",
    "tetris",
    "chess",
    "board",
    "dom",
    "button",
)
_PYTHON_KEYWORDS = (
    "python",
    "pytest",
    "cli",
    "fastapi",
    "flask",
    "django",
    "pyproject",
    ".py",
)
_BUGFIX_KEYWORDS = (
    "fix",
    "bug",
    "broken",
    "doesn't work",
    "does not work",
    "not working",
    "error",
    "crash",
    "fail",
    "refactor",
    "debug",
    "continue",
)


@dataclass(frozen=True)
class Skill:
    """Short domain checklist loaded on demand into Planner/Worker prompts."""

    name: str
    content: str


def select_skills(
    *,
    user_request: str,
    repo_map: str = "",
    project_root: Path | None = None,
    max_skills: int = MAX_SELECTED_SKILLS,
) -> list[Skill]:
    """Deterministically select up to `max_skills` relevant checklists (zero LLM calls)."""
    req = user_request.lower()
    files = repo_map.lower()
    chosen_names: list[str] = []

    is_web = (
        any(ext in files for ext in (".html", ".css", ".js", ".jsx", ".ts", ".tsx"))
        or _has_keyword(req, _WEB_KEYWORDS)
    )
    is_python = (".py" in files) or _has_keyword(req, _PYTHON_KEYWORDS)
    is_bugfix = _has_keyword(req, _BUGFIX_KEYWORDS) and (
        bool(files) and "(empty directory)" not in files
    )

    if is_web:
        chosen_names.append("web_app")
    if is_python and not is_web:
        chosen_names.append("python_app")
    elif is_python and len(chosen_names) < max_skills:
        chosen_names.append("python_app")
    if is_bugfix:
        chosen_names.append("bugfix_refactor")

    skills: list[Skill] = []
    for name in chosen_names[:max_skills]:
        skill = _load_skill(name, project_root=project_root)
        if skill is not None:
            skills.append(skill)
    return skills


def format_skills_brief(skills: list[Skill]) -> str:
    """Render selected skills as a compact prompt block, or empty string if none."""
    if not skills:
        return ""
    return "\n\n".join(skill.content.strip() for skill in skills)


def _has_keyword(text: str, keywords: tuple[str, ...]) -> bool:
    return any(re.search(rf"\b{re.escape(kw)}\b", text) for kw in keywords)


def _load_skill(name: str, *, project_root: Path | None = None) -> Skill | None:
    """Load skill from project-local .agent/skills/<name>.md first, else builtin skills/."""
    candidates: list[Path] = []
    if project_root is not None:
        candidates.append(project_root.resolve() / ".agent" / "skills" / f"{name}.md")
    candidates.append(SKILLS_DIR / f"{name}.md")
    for path in candidates:
        if path.is_file():
            try:
                text = path.read_text(encoding="utf-8").strip()
            except OSError:
                continue
            if text:
                return Skill(name=name, content=text)
    return None
