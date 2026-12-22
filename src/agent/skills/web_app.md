# Web App & Browser Game Checklist

- **Exact cross-file wiring**: Every `id` and `class` used by `script.js` (`getElementById`, `querySelector`, `classList`) and `style.css` (`#id`, `.class`) MUST match `index.html` verbatim.
- **Complete playable interaction loop**: Wire all user inputs (`click`, `contextmenu` with `e.preventDefault()`, `change`, reset/new-game buttons). Never leave interactive elements or board cells without working event listeners.
- **CSS grid & layout**: Set grid columns dynamically from JS (e.g. `style.gridTemplateColumns = \`repeat(${cols}, ...)\`` or `--cols` CSS variable used by `grid-template-columns: repeat(var(--cols), ...)`) so grids never collapse into 1 column.
- **Global theming**: Apply theme CSS variables (`background-color`, `color`) directly on `body` as well as containers/buttons/cells so light/dark mode updates the entire page, not just a few buttons.
- **State & dimensions**: Keep `width`/`height` (or `rows`/`cols`) explicit—never take `Math.sqrt` of an already 1D dimension. Clear timers, sets, and DOM children cleanly on difficulty change or reset.
- **Verify syntax**: Run `node --check <file>.js` after JS edits and confirm zero syntax errors.
