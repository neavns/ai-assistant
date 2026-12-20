"""Static HTML dashboard generator for .eval_results/ JSON reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

TEMPLATE_PATH = Path(__file__).parent / "templates" / "dashboard.html"
DATA_PLACEHOLDER = "__EVAL_DATA_JSON__"


def load_eval_reports(results_dir: Path) -> list[dict[str, Any]]:
    """Load all valid eval report JSON files from results_dir, sorted newest-first."""
    if not results_dir.exists():
        return []
    reports: list[dict[str, Any]] = []
    for path in sorted(results_dir.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(raw, dict) or "model" not in raw or "cases" not in raw:
            continue
        raw.setdefault("report_file", path.name)
        reports.append(raw)
    reports.sort(key=lambda r: str(r.get("timestamp", "")), reverse=True)
    return reports


def build_dashboard(
    results_dir: Path = Path(".eval_results"),
    output_dir: Path = Path("docs"),
) -> tuple[Path, int]:
    """Generate docs/index.html (self-contained) and docs/eval_data.json from results_dir."""
    reports = load_eval_reports(results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Escape </script> defensively when embedding JSON in an HTML <script> tag.
    embedded_json = json.dumps(reports, indent=2).replace("</", "<\\/")
    data_path = output_dir / "eval_data.json"
    data_path.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")

    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    html = template.replace(DATA_PLACEHOLDER, embedded_json)
    index_path = output_dir / "index.html"
    index_path.write_text(html, encoding="utf-8")
    return index_path, len(reports)


if __name__ == "__main__":
    out_path, count = build_dashboard()
    print(f"Built {out_path} ({count} report(s))")
