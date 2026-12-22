"""Zero-dependency cross-file HTML/CSS/JS contract verification using stdlib."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

from agent.tools.safety import is_excluded_path

WEB_EXTENSIONS = {".html", ".htm", ".css", ".js", ".mjs"}
_INTERACTIVE_TAGS = {"button", "select", "input", "form"}
_JS_ID_REF_RE = re.compile(
    r"""(?:getElementById\(\s*['"]([^'"]+)['"]\s*\)|querySelector(?:All)?\(\s*['"]#([A-Za-z_][A-Za-z0-9_-]*)['"])"""
)
_JS_ID_DEF_RE = re.compile(
    r"""(?:\.id\s*=\s*['"]([^'"]+)['"]|setAttribute\(\s*['"]id['"]\s*,\s*['"]([^'"]+)['"]\)|id=["']([A-Za-z_][A-Za-z0-9_-]*)["'])"""
)
_CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_CSS_BLOCK_RE = re.compile(r"\{[^{}]*\}")
_CSS_ID_SEL_RE = re.compile(r"#([A-Za-z_][A-Za-z0-9_-]*)")
_JS_CELL_CREATE_RE = re.compile(r"""(?:className\s*=\s*['"][^'"]*\bcell\b|classList\.add\(\s*['"]cell['"])""")
_JS_CLICK_RE = re.compile(r"""(?:addEventListener\(\s*['"](?:click|pointerdown|mousedown)['"]|\.onclick\s*=)""")


@dataclass
class _HtmlInventory:
    ids: set[str] = field(default_factory=set)
    classes: set[str] = field(default_factory=set)
    interactive_ids: dict[str, tuple[str, str]] = field(default_factory=dict)  # id -> (tag, rel_html)
    local_assets: list[tuple[str, str]] = field(default_factory=list)  # (rel_html, asset_path)


class _DomCollector(HTMLParser):
    def __init__(self, rel_html: str, inv: _HtmlInventory) -> None:
        super().__init__()
        self._rel_html = rel_html
        self._inv = inv

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        el_id = attr_map.get("id", "").strip()
        if el_id:
            self._inv.ids.add(el_id)
            if tag.lower() in _INTERACTIVE_TAGS:
                self._inv.interactive_ids[el_id] = (tag.lower(), self._rel_html)
        for cls in attr_map.get("class", "").split():
            if cls:
                self._inv.classes.add(cls)
        if tag.lower() == "script":
            src = attr_map.get("src", "").strip()
            if src and not _is_external_url(src):
                self._inv.local_assets.append((self._rel_html, src))
        elif tag.lower() == "link" and "stylesheet" in attr_map.get("rel", "").lower():
            href = attr_map.get("href", "").strip()
            if href and not _is_external_url(href):
                self._inv.local_assets.append((self._rel_html, href))


def check_web_contracts(project_root: Path, changed_files: list[str] | None = None) -> list[str]:
    """Return deterministic cross-file HTML/CSS/JS contract issues, or [] when clean."""
    root = project_root.resolve()
    if changed_files and not any(Path(f).suffix.lower() in WEB_EXTENSIONS for f in changed_files):
        return []

    html_files = _collect_files(root, {".html", ".htm"})
    if not html_files:
        return []

    inv = _HtmlInventory()
    for hf in html_files:
        rel = str(hf.relative_to(root))
        try:
            parser = _DomCollector(rel, inv)
            parser.feed(hf.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue

    js_files = [
        f for f in _collect_files(root, {".js", ".mjs"}) if not _is_test_script(f.name)
    ]
    css_files = _collect_files(root, {".css"})

    issues: list[str] = []
    # 1. Missing linked script/stylesheet assets
    for rel_html, asset in inv.local_assets:
        clean_asset = asset.split("?", 1)[0].split("#", 1)[0]
        if not clean_asset:
            continue
        asset_path = (root / Path(rel_html).parent / clean_asset).resolve()
        if not asset_path.is_file():
            issues.append(f"{rel_html} links missing asset '{clean_asset}'")

    # Collect JS ID definitions, references, and interaction cues
    js_defined_ids: set[str] = set()
    js_refs: list[tuple[str, str]] = []
    all_js_text = ""
    creates_cells = False
    has_click_handler = False
    for jf in js_files:
        rel = str(jf.relative_to(root))
        try:
            text = jf.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        all_js_text += "\n" + text
        for m in _JS_ID_DEF_RE.finditer(text):
            val = next((g for g in m.groups() if g), "")
            if val:
                js_defined_ids.add(val)
        for m in _JS_ID_REF_RE.finditer(text):
            ref_id = m.group(1) or m.group(2)
            if ref_id:
                js_refs.append((rel, ref_id))
        if _JS_CELL_CREATE_RE.search(text):
            creates_cells = True
        if _JS_CLICK_RE.search(text):
            has_click_handler = True

    known_ids = inv.ids | js_defined_ids
    avail_hint = f" (available HTML IDs: {', '.join(sorted(inv.ids)[:10])})" if inv.ids else ""

    # 2. JS references to missing HTML IDs
    reported: set[tuple[str, str]] = set()
    for rel, ref_id in js_refs:
        if ref_id not in known_ids and (rel, ref_id) not in reported:
            reported.add((rel, ref_id))
            hint = f" (did you mean class '.{ref_id}'?)" if ref_id in inv.classes else avail_hint
            issues.append(f"{rel} references '#{ref_id}', which is not in HTML{hint}")

    # 3. CSS #id selectors missing from HTML
    for cf in css_files:
        rel = str(cf.relative_to(root))
        try:
            css_text = cf.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for sel_id in _extract_css_id_selectors(css_text):
            if sel_id not in known_ids and (rel, sel_id) not in reported:
                reported.add((rel, sel_id))
                hint = f" (did you mean '.{sel_id}'?)" if sel_id in inv.classes else avail_hint
                issues.append(f"{rel} styles '#{sel_id}', which is not an HTML id{hint}")

    # 4. Unwired interactive HTML controls (when JS exists)
    if js_files:
        for el_id, (tag, rel_html) in sorted(inv.interactive_ids.items()):
            if el_id not in all_js_text:
                issues.append(
                    f"{rel_html} defines <{tag} id=\"{el_id}\"> but no JS file references '{el_id}'"
                )

    # 5. Board/grid cells created dynamically with zero click handlers
    if creates_cells and not has_click_handler:
        issues.append(
            "JS creates '.cell' elements dynamically but defines no click event listener ('click'/'onclick')"
        )

    return issues


def _extract_css_id_selectors(css_text: str) -> list[str]:
    """Strip comments and declaration blocks so only CSS selectors remain, then extract #ids."""
    cleaned = _CSS_COMMENT_RE.sub("", css_text)
    # Iteratively strip innermost { ... } blocks to handle @media nesting cleanly
    prev = None
    while prev != cleaned:
        prev = cleaned
        cleaned = _CSS_BLOCK_RE.sub(" ", cleaned)
    seen: list[str] = []
    for m in _CSS_ID_SEL_RE.finditer(cleaned):
        ident = m.group(1)
        if ident not in seen:
            seen.append(ident)
    return seen


def _collect_files(root: Path, extensions: set[str]) -> list[Path]:
    found: list[Path] = []
    for item in sorted(root.rglob("*")):
        if is_excluded_path(root, item) or not item.is_file():
            continue
        if item.suffix.lower() in extensions:
            found.append(item)
    return found


def _is_external_url(ref: str) -> bool:
    lower = ref.lower()
    return lower.startswith(("http://", "https://", "//", "data:"))


def _is_test_script(name: str) -> bool:
    lower = name.lower()
    return (
        lower.startswith("test")
        or lower.endswith(".test.js")
        or lower.endswith(".spec.js")
    )
