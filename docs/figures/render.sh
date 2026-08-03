#!/usr/bin/env bash
# Regenerate the architecture figures (and a printable HTML) from the mermaid
# sources in this directory. Requires node/npx; downloads mermaid-cli on demand.
#
#   ./docs/figures/render.sh
#
# The SVGs are committed so the docs render everywhere (GitHub, VS Code preview,
# plain browsers, print-to-PDF) without a mermaid runtime. They are emitted with
# htmlLabels disabled and explicit width/height so they stay valid when a browser
# loads them as <img> and when a print engine rasterises them.
set -euo pipefail

cd "$(dirname "$0")"
MMDC=(npx -y @mermaid-js/mermaid-cli@11 -b white -c mmdc.json)

# -I gives each SVG a distinct element id; mermaid derives its internal marker,
# clip-path and CSS-rule ids from it, so without this the figures collide when
# more than one is inlined into the same HTML page.
"${MMDC[@]}" -i dataflow.mmd                -o dataflow.svg                -w 1100 -I fig-dataflow
"${MMDC[@]}" -i classes-composition.mmd     -o classes-composition.svg     -w 1200 -I fig-classes-composition
"${MMDC[@]}" -i classes-implementations.mmd -o classes-implementations.svg -w 1200 -I fig-classes-impl

# mermaid-cli emits width="100%" + a max-width style for some diagram types,
# which leaves the intrinsic size undefined when the SVG is used as an image.
python3 - <<'PY'
import re
for f in ("dataflow.svg", "classes-composition.svg", "classes-implementations.svg"):
    s = open(f).read()
    w, h = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', s).groups()
    head = s.split(">", 1)[0]
    s = re.sub(r'^(<svg[^>]*?) width="[^"]*"', r"\1", s, count=1)
    s = re.sub(r'^(<svg[^>]*?) height="[^"]*"', r"\1", s, count=1)
    s = s.replace("<svg", '<svg width="%d" height="%d"' % (round(float(w)), round(float(h))), 1)
    s = re.sub(r'style="max-width:\s*[\d.]+px;\s*', 'style="', s, count=1)
    open(f, "w").write(s)
    print("wrote", f, "%dx%d" % (round(float(w)), round(float(h))))
PY

# Self-contained printable page: docs/ARCHITECTURE.html (SVGs inlined, so it can
# be opened straight from disk in any browser and printed with Ctrl+P).
python3 build_html.py
