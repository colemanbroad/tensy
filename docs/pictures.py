"""Draw what `tensy run` shows in a terminal as SVG files, because GitHub leaves out terminal colors. Run with just pictures."""

import re
import subprocess
from collections import defaultdict
from html import escape
from pathlib import Path

ROOT = Path(__file__).parent.parent
RUNS = {"spiral": "spiral", "motion": "motion", "beam": "elasticity poisson", "mandel": "mandel"}
INK, BACK = "#d5d9e3", "#15171f"
SIZE = 8  # width of a character, and of a pixel
LINE = 2 * SIZE
PAD = 2 * SIZE

## Color of the text or background that a terminal code selects, else None.
def color(code, kind):
    found = re.search(rf"{kind};2;(\d+);(\d+);(\d+)", code)
    return "#%02x%02x%02x" % tuple(map(int, found.groups())) if found else None

## Pixels as {color: [x y width]}, and the other characters as (x, line, text).
def parse(lines):
    pixels, texts = defaultdict(list), []
    for row, line in enumerate(lines):
        at, code = 0, ""
        for new, blocks, text in re.findall(r"\x1b\[([\d;]*)m|([▀▄]+)|([^\x1b▀▄]+)", line):
            if blocks:
                halves = [color(code, 38), color(code, 48)]
                if blocks[0] == "▄":
                    halves.reverse()
                for half, c in enumerate(halves):
                    if c:
                        pixels[c].append((at, 2 * row + half, len(blocks)))
            elif text:
                texts.append((at, row, text))
            else:
                code = new
            at += len(blocks + text)
    return pixels, texts

def svg(command, lines):
    pixels, texts = parse(lines)
    wide = max(80, len(command) + 2) * SIZE + 2 * PAD
    high = (len(lines) + 3) * LINE + 2 * PAD
    top = PAD + 3 * LINE
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {wide} {high}" width="{wide}" height="{high}">',
           f'<rect width="{wide}" height="{high}" rx="10" fill="{BACK}"/>']
    out += [f'<circle cx="{PAD + 6 + 20 * i}" cy="{PAD + 4}" r="6" fill="{c}"/>' for i, c in enumerate(("#ff5f57", "#febc2e", "#28c840"))]
    out.append(f'<g font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace" font-size="13" fill="{INK}" style="white-space:pre">')
    for at, row, text in [(0, -1, "$ " + command), *texts]:
        if text.strip():
            x, text = at + len(text) - len(text.lstrip()), text.strip()
            out.append(f'<text x="{PAD + x * SIZE}" y="{top + row * LINE + 12}" textLength="{len(text) * SIZE}">{escape(text)}</text>')
    out.append(f'</g><g shape-rendering="crispEdges" transform="translate({PAD} {top}) scale({SIZE})">')
    for c, runs in pixels.items():
        out.append(f'<path fill="{c}" d="' + "".join(f"M{x} {y}h{n}v1h-{n}z" for x, y, n in runs) + '"/>')
    return "\n".join(out + ["</g></svg>", ""])

def main():
    folder = ROOT / "docs/pictures"
    folder.mkdir(exist_ok=True)
    subprocess.run(["go", "-C", "go", "build", "-o", "tensy", "./cmd/tensy"], cwd=ROOT, check=True)
    for name, files in RUNS.items():
        command = " ".join(["tensy run", *(f"examples/{f}.tensy" for f in files.split())])
        shown = subprocess.run("CLICOLOR_FORCE=1 go/" + command, shell=True, cwd=ROOT, capture_output=True, text=True, check=True).stdout
        (folder / f"{name}.svg").write_text(svg(command, shown.rstrip("\n").split("\n")))

if __name__ == "__main__":
    main()
