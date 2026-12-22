"""Tests for zero-dependency cross-file HTML/CSS/JS contract verification."""

from pathlib import Path

from agent.tools.verify import run_auto_verify
from agent.tools.web_verify import check_web_contracts


def test_web_verify_passes_on_consistent_app_and_ignores_hex_colors(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text(
        """<!DOCTYPE html>
<html>
<head><link rel="stylesheet" href="style.css"></head>
<body>
  <div class="game-container">
    <button id="theme-toggle">Theme</button>
    <div id="game-board"></div>
  </div>
  <script src="script.js"></script>
</body>
</html>
""",
        encoding="utf-8",
    )
    (tmp_path / "style.css").write_text(
        """body { background: #1e1e1e; color: #f0f0f0; }
#game-board { display: grid; border: 1px solid #444; }
@media (max-width: 600px) { #game-board { gap: 2px; } }
""",
        encoding="utf-8",
    )
    (tmp_path / "script.js").write_text(
        """const board = document.getElementById('game-board');
const btn = document.getElementById('theme-toggle');
btn.addEventListener('click', () => document.body.classList.toggle('dark'));
const cell = document.createElement('div');
cell.className = 'cell';
cell.addEventListener('click', () => {});
board.appendChild(cell);
""",
        encoding="utf-8",
    )

    assert check_web_contracts(tmp_path, ["index.html", "style.css", "script.js"]) == []


def test_web_verify_catches_id_class_mismatches_unwired_buttons_and_missing_clicks(
    tmp_path: Path,
) -> None:
    (tmp_path / "index.html").write_text(
        """<!DOCTYPE html>
<html>
<head><link rel="stylesheet" href="missing.css"></head>
<body>
  <div class="game-container">
    <button id="new-game-btn">New</button>
    <div id="game-board-container"></div>
  </div>
  <script src="script.js"></script>
</body>
</html>
""",
        encoding="utf-8",
    )
    (tmp_path / "style.css").write_text(
        "#game-container { padding: 10px; }\n#game-board { display: grid; }\n",
        encoding="utf-8",
    )
    (tmp_path / "script.js").write_text(
        """const board = document.getElementById('game-board');
const cell = document.createElement('div');
cell.className = 'cell';
board.appendChild(cell);
""",
        encoding="utf-8",
    )

    issues = check_web_contracts(tmp_path, ["script.js"])
    joined = "\n".join(issues)
    assert "missing asset 'missing.css'" in joined
    assert "script.js references '#game-board'" in joined
    assert "style.css styles '#game-container'" in joined
    assert "did you mean '.game-container'?" in joined
    assert 'defines <button id="new-game-btn">' in joined
    assert "no click event listener" in joined

    auto = run_auto_verify(tmp_path, ["script.js"])
    assert "Cross-file web contract warnings:" in auto
    assert "no click event listener" in auto
