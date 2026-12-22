"""Tests for lightweight on-demand skill checklist selection."""

from pathlib import Path

from agent.core.skills import format_skills_brief, select_skills


def test_select_skills_matches_web_app_request() -> None:
    skills = select_skills(
        user_request="create a minesweeper clone with dark theme",
        repo_map="(empty directory)",
    )
    assert [s.name for s in skills] == ["web_app"]
    brief = format_skills_brief(skills)
    assert "Exact cross-file wiring" in brief


def test_select_skills_matches_web_and_bugfix_on_existing_repo() -> None:
    skills = select_skills(
        user_request="fix the broken board and theme toggle",
        repo_map="index.html\nstyle.css\nscript.js",
    )
    assert [s.name for s in skills] == ["web_app", "bugfix_refactor"]


def test_select_skills_matches_python_project() -> None:
    skills = select_skills(
        user_request="add a json export subcommand",
        repo_map="pyproject.toml\nsrc/app.py",
    )
    assert [s.name for s in skills] == ["python_app"]


def test_select_skills_prefers_project_local_override(tmp_path: Path) -> None:
    local_skill = tmp_path / ".agent" / "skills" / "web_app.md"
    local_skill.parent.mkdir(parents=True)
    local_skill.write_text("# Custom Local Web Rules\n- Use data-testid attributes.\n", encoding="utf-8")

    skills = select_skills(
        user_request="build a web game",
        repo_map="(empty directory)",
        project_root=tmp_path,
    )
    assert len(skills) == 1
    assert "Use data-testid attributes." in skills[0].content
