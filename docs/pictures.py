"""Draw what `tensy run` shows in a terminal as SVG files, because GitHub leaves out terminal colors. Run with just pictures."""

import base64
import fcntl
import os
import pty
import re
import struct
import subprocess
import termios
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path

ROOT = Path(__file__).parent.parent
RUNS = {
    "spiral": "examples/spiral.tensy",
    "loss": "--probe 'g/loss[step=::10]' examples/spiral.tensy",
    "flow": "examples/flow.tensy seed=0",
    "motion": "examples/motion.tensy",
    "beam": "examples/elasticity.tensy",
    "mandel": "examples/mandel.tensy",
    "attention": "examples/attention.tensy",
    "stardist": "examples/stardist.tensy seed=0",
    "cover": "examples/cover.tensy examples/cover.plan",
    "sweep": "examples/sweep.tensy examples/sweep.plan",
}
PAUSE = {"spiral": 2, "flow": 2, "beam": 1, "mandel": 2, "stardist": 2, "cover": 2}  # seconds before a film starts again
DOTS = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (0, 3), (1, 3)]  # x and y for each bit of a braille sign
INK, BACK = "#d5d9e3", "#15171f"
SIZE = 8  # width of a character, and of a pixel
LINE = 2 * SIZE
PAD = 2 * SIZE

## Start a command in a terminal of 50 lines with 80 characters, and return all it prints.
def record(args):
    ours, theirs = pty.openpty()
    fcntl.ioctl(theirs, termios.TIOCSWINSZ, struct.pack("HHHH", 50, 80, 0, 0))
    env = {**os.environ, "TERM": "xterm-256color", "COLORTERM": "truecolor", "NO_COLOR": ""}
    run = subprocess.Popen("go/tensy run " + args, shell=True, cwd=ROOT, env=env, stdout=theirs, stderr=theirs)
    os.close(theirs)
    out = b""
    while True:
        try:
            part = os.read(ours, 1 << 16)
        except OSError:  # Linux reports the end this way
            break
        if not part:
            break
        out += part
    os.close(ours)
    assert run.wait() == 0, out.decode()
    return out.decode().replace("\r\n", "\n")

## Lines before the film, the lines of each of its frames, and lines after it. Without a film, all lines come first.
def cut(text):
    before, *frames = re.split(r"\x1b\[\?2026h(?:\x1b\[\d+F)?", re.sub(r"\x1b\[(K|\?25[lh])", "", text))
    after = ""
    if frames:
        frames[-1], after = frames[-1].split("\x1b[?2026l")
    frames = [f.replace("\x1b[?2026l", "").splitlines() for f in frames]
    shown = [int(re.search(r"=(\d+)", f[0])[1]) for f in frames]
    assert shown == list(range(len(frames))), "The computer was too busy to show every frame. Try again."
    return before.splitlines(), frames, after.splitlines()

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

## Safari misplaces characters after two spaces, so each part between them gets its own place.
def write(texts):
    return [f'<text x="{(at + m.start()) * SIZE}" y="{row * LINE + 12}" textLength="{len(m[0]) * SIZE}">{escape(m[0])}</text>'
            for at, row, text in texts for m in re.finditer(r"\S+( \S+)*", text)]

## Lines that stay.
def still(lines):
    pixels, dots, texts = parse(lines)
    out = write(texts) + [f'<g shape-rendering="crispEdges" transform="scale({SIZE})">']
    for c, runs in pixels.items():
        out.append(f'<path fill="{c}" d="' + "".join(f"M{x} {y}h{n}v1h-{n}z" for x, y, n in runs) + '"/>')
    out.append(f'</g><g stroke-width="0.32" stroke-linecap="round" transform="scale({SIZE})">')
    for c, spots in dots.items():
        out.append(f'<path stroke="{c}" d="' + "".join(f"M{x:g} {y:g}h0" for x, y in spots) + '"/>')
    return out + ["</g>"]

## An image from rows of colors.
def png(rows):
    part = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    head = struct.pack(">IIBBBBB", len(rows[0]), len(rows), 8, 2, 0, 0, 0)
    body = zlib.compress(b"".join(b"\0" + bytes.fromhex("".join(r).replace("#", "")) for r in rows), 9)
    return b"\x89PNG\r\n\x1a\n" + part(b"IHDR", head) + part(b"IDAT", body) + part(b"IEND", b"")

## Frames below each other, behind a window that shows one of them at a time.
def film(frames, pause):
    wide, high, n = 80, len(frames[0]), len(frames)
    rows, moving = [], []
    fixed = [t for t in parse(frames[-1])[2] if t[1] > 0]  # all but the position in the first line
    for i, frame in enumerate(frames):
        pixels, _, texts = parse(frame)
        image = [[BACK] * wide for _ in range(2 * high)]
        for c, runs in pixels.items():
            for x, y, length in runs:
                image[y][x:x + length] = [c] * length
        rows += image
        moving += write([(x, i * high + y, text) for x, y, text in texts if y == 0])
    seconds = 5 + pause
    data = base64.b64encode(png(rows)).decode()
    return [f'<style>.film{{transform:translateY(-{(n - 1) * high * LINE}px);animation:film {seconds}s steps({n - 1}) infinite}}'
            f'@keyframes film{{0%{{transform:none}}{500 * (n - 1) / n / seconds:.3f}%{{transform:translateY(-{(n - 1) * high * LINE}px)}}}}'
            '@media(prefers-reduced-motion){.film{animation:none}}</style>',
            f'<svg width="{wide * SIZE}" height="{high * LINE}"><g class="film">',
            f'<image width="{wide * SIZE}" height="{n * high * LINE}" preserveAspectRatio="none" style="image-rendering:pixelated" href="data:image/png;base64,{data}"/>',
            *moving, "</g></svg>", *write(fixed)]

def svg(command, before, frames, after, pause):
    high = len(frames[0]) if frames else 0
    wide = max(80, len(command) + 2, *(at + len(text) for at, _, text in parse(before + after)[2])) * SIZE + 2 * PAD
    lines = 3 + len(before) + high + len(after)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {wide} {lines * LINE + 2 * PAD}" width="{wide}" height="{lines * LINE + 2 * PAD}">',
           f'<rect width="{wide}" height="{lines * LINE + 2 * PAD}" rx="10" fill="{BACK}"/>']
    out += [f'<circle cx="{PAD + 6 + 20 * i}" cy="{PAD + 4}" r="6" fill="{c}"/>' for i, c in enumerate(("#ff5f57", "#febc2e", "#28c840"))]
    out.append(f'<g font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace" font-size="13" fill="{INK}" style="white-space:pre">')
    row = 1
    for part, lines in ((write([(0, 0, "$ " + command)]), 1), (still(before), len(before)), (film(frames, pause) if frames else [], high), (still(after), len(after))):
        out += [f'<g transform="translate({PAD} {PAD + row * LINE + LINE})">', *part, "</g>"]
        row += lines
    return "\n".join(out + ["</g></svg>", ""])

def main():
    folder = ROOT / "docs/pictures"
    folder.mkdir(exist_ok=True)
    subprocess.run(["go", "-C", "go", "build", "-o", "tensy", "./cmd/tensy"], cwd=ROOT, check=True)
    with ThreadPoolExecutor() as pool:
        prints = list(pool.map(record, RUNS.values()))
    for (name, args), text in zip(RUNS.items(), prints):
        before, frames, after = cut(text)
        if name == "loss":  # the results of main come first
            before, frames, after = ["…"], [], after
        (folder / f"{name}.svg").write_text(svg("tensy run " + args, before, frames, after, PAUSE.get(name, 0)))

if __name__ == "__main__":
    main()
