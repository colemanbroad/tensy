"""Draw what `tensy run` shows in a terminal as SVG files, because GitHub leaves out terminal colors. Run with just pictures."""

import re
import subprocess
from collections import defaultdict
from html import escape
from pathlib import Path

ROOT = Path(__file__).parent.parent
RUNS = {
    "spiral": "examples/spiral.tensy",
    "loss": "--probe 'g/loss[step=::10]' examples/spiral.tensy",
    "motion": "examples/motion.tensy",
    "beam": "examples/elasticity.tensy examples/poisson.tensy",
    "mandel": "examples/mandel.tensy",
}
DOTS = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (0, 3), (1, 3)]  # x and y for each bit of a braille sign
INK, BACK = "#d5d9e3", "#15171f"
SIZE = 8  # width of a character, and of a pixel
LINE = 2 * SIZE
PAD = 2 * SIZE

## Color of the text or background that a terminal code selects, else None.
def color(code, kind):
    found = re.search(rf"{kind};2;(\d+);(\d+);(\d+)", code)
    return "#%02x%02x%02x" % tuple(map(int, found.groups())) if found else None

## Pixels as {color: [x y width]}, dots as {color: [x y]}, and the other characters as (x, line, text).
def parse(lines):
    pixels, dots, texts = defaultdict(list), defaultdict(list), []
    for row, line in enumerate(lines):
        at, code = 0, ""
        for new, blocks, braille, text in re.findall(r"\x1b\[([\d;]*)m|([▀▄]+)|([\u2800-\u28ff]+)|([^\x1b▀▄\u2800-\u28ff]+)", line):
            if blocks:
                halves = [color(code, 38), color(code, 48)]
                if blocks[0] == "▄":
                    halves.reverse()
                for half, c in enumerate(halves):
                    if c:
                        pixels[c].append((at, 2 * row + half, len(blocks)))
            elif braille:
                dots[color(code, 38) or INK] += [(at + i + (x + 0.5) / 2, 2 * row + (y + 0.5) / 2)
                                                 for i, sign in enumerate(braille) for bit, (x, y) in enumerate(DOTS) if ord(sign) >> bit & 1]
            elif text:
                texts.append((at, row, text))
            else:
                code = new
            at += len(blocks + braille + text)
    return pixels, dots, texts

def svg(command, lines):
    pixels, dots, texts = parse(lines)
    wide = max(80, len(command) + 2, *(at + len(text) for at, _, text in texts)) * SIZE + 2 * PAD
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
    if dots:
        out.append(f'</g><g stroke-width="0.32" stroke-linecap="round" transform="translate({PAD} {top}) scale({SIZE})">')
    for c, spots in dots.items():
        out.append(f'<path stroke="{c}" d="' + "".join(f"M{x:g} {y:g}h0" for x, y in spots) + '"/>')
    return "\n".join(out + ["</g></svg>", ""])

def main():
    folder = ROOT / "docs/pictures"
    folder.mkdir(exist_ok=True)
    subprocess.run(["go", "-C", "go", "build", "-o", "tensy", "./cmd/tensy"], cwd=ROOT, check=True)
    for name, args in RUNS.items():
        command = "tensy run " + args
        shown = subprocess.run("CLICOLOR_FORCE=1 go/" + command, shell=True, cwd=ROOT, capture_output=True, text=True, check=True).stdout
        lines = shown.rstrip("\n").split("\n")
        if name == "loss":  # the results of main come first
            lines = ["…", *lines[-10:]]
        (folder / f"{name}.svg").write_text(svg(command, lines))

if __name__ == "__main__":
    main()
