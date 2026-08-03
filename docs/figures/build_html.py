#!/usr/bin/env python3
"""Build docs/ARCHITECTURE.html -- a self-contained, print-ready page.

Converts ARCHITECTURE.md with `npx marked`, then inlines the figure SVGs so the
file can be opened straight from disk in any browser (Edge included) and printed
to PDF with no network access and no mermaid runtime.

Run via docs/figures/render.sh.
"""
import re
import subprocess
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent
MD = DOCS / "ARCHITECTURE.md"
OUT = DOCS / "ARCHITECTURE.html"

CSS = """
:root { color-scheme: light; }
body {
  font: 16px/1.6 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
  color: #111; background: #fff;
  max-width: 46rem; margin: 2rem auto; padding: 0 1.25rem;
}
h1, h2 { line-height: 1.25; margin-top: 2rem; }
h1 { border-bottom: 1px solid #ddd; padding-bottom: .3rem; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
       font-size: .875em; background: #f4f4f5; padding: .1em .3em; border-radius: 3px; }
pre { background: #f4f4f5; padding: .7rem .9rem; border-radius: 4px; overflow-x: auto; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; width: 100%; font-size: .8rem; }
th, td { border: 1px solid #ccc; padding: .35rem .5rem; text-align: left; vertical-align: top; }
th { background: #f4f4f5; }
figure { margin: 1.5rem 0; text-align: center; }
figure svg { display: block; margin: 0 auto; width: auto; height: auto; max-width: 100%; }
figcaption { font-size: .8rem; color: #555; margin-top: .5rem; }
@page { size: A4; margin: 14mm; }
@media print {
  body { max-width: none; margin: 0; font-size: 11pt; }
  a { color: inherit; text-decoration: none; }
  h1, h2 { break-after: avoid; }
  tr { break-inside: avoid; }
  /* a diagram can't straddle a page break, so keep it whole and cap it to the
     printable height -- an oversized figure then moves to the next page */
  figure { break-inside: avoid; }
  figure svg { max-height: 235mm; }
}
"""

IMG = re.compile(r'<p><img src="([^"]+)" alt="([^"]*)"\s*/?></p>')


def inline_svg(match: re.Match) -> str:
    src, alt = match.group(1), match.group(2)
    path = DOCS / src
    if path.suffix != ".svg" or not path.exists():
        return match.group(0)
    svg = path.read_text()
    svg = svg[svg.index("<svg"):]
    return f"<figure>{svg}<figcaption>{' '.join(alt.split())}</figcaption></figure>"


def main() -> None:
    body = subprocess.run(
        ["npx", "-y", "marked@15", "--gfm", "-i", str(MD)],
        check=True, capture_output=True, text=True,
    ).stdout
    body = IMG.sub(inline_svg, body)

    OUT.write_text(
        '<!doctype html>\n<html lang="en">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<title>Architecture -- mind-model</title>\n"
        f"<style>{CSS}</style>\n</head>\n<body>\n{body}</body>\n</html>\n"
    )
    print("wrote", OUT)


if __name__ == "__main__":
    main()
