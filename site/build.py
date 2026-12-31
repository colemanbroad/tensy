"""Build the website in _site from the README, docs/ and examples/. Types and links come from the language server. Run with just site."""

# /// script
# requires-python = ">=3.11"
# dependencies = ["markdown-it-py==4.4.0"]
# ///

import json
import os
import re
import shutil
import subprocess
import tempfile
from html import escape, unescape
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "_site"
HOLD = tempfile.TemporaryDirectory()  # deleted at the end
TEMP = Path(HOLD.name).resolve()
GITHUB = "https://github.com/colemanbroad/tensy"
SITE = "https://colemanbroad.github.io/tensy/"

README, TOUR, GRAMMAR, PLAN, EDITOR = "README.md", "docs/tour.md", "docs/grammar.md", "docs/plan.md", "tree-sitter-tensy/README.md"
# The sidebar: the address of each page, its name there, its document and, for the README, the section it shows.
MENU = {
    "Get started": [
        ("try", "Try it", README, "Try it"),
        ("tour", "A short tour", TOUR, None),
        ("translate", "From PyTorch and JAX", README, "From PyTorch and JAX"),
        ("data", "Your own data", README, "Bring your own data"),
        ("jax", "JAX and PyTorch", README, "Call it from JAX and PyTorch"),
        ("vscode", "VS Code", "vscode/README.md", None),
        ("editor", "Helix and Tree-sitter", EDITOR, None),
    ],
    "Tensor operations": [
        ("norms", "Four norms", README, "Normalization over groups of axes"),
        ("attention", "Attention", README, "Attention over time and space"),
        ("per-example", "Per-example gradients", README, "Per-example gradients"),
        ("graphs", "Graphs", README, "Aggregation along graph edges"),
        ("convolution", "Convolutions", README, "Convolution as a sum over offsets"),
        ("paths", "Shortest paths", README, "Shortest paths by repeated squaring"),
        ("small", "LoRA, RoPE, CLIP, MAML", README, "LoRA, rotary embeddings, CLIP and MAML"),
    ],
    "Worked examples": [
        ("train", "Train a network", README, "Training a spiral classifier"),
        ("flow", "Flow matching on two spirals", README, "Flow matching on two spirals"),
        ("motion", "Orbits and throws", README, "Forces from potential energy"),
        ("elements", "Finite elements", README, "Elastic forces on a triangular mesh"),
        ("mandelbrot", "Mandelbrot", README, "The Mandelbrot set"),
        ("sweep", "Eight learning rates", README, "A sweep over learning rates"),
    ],
    "How it works": [
        ("concerns", "Execution plans", README, "Logging, memory and precision"),
        ("mistakes", "Shape checking", README, "Shape checking and assertions"),
        ("speed", "Benchmarks", README, "CPU and GPU benchmarks"),
    ],
    "Reference": [
        ("language", "The language", GRAMMAR, None),
        ("plan", "Plans", PLAN, None),
        ("examples/stdlib", "Standard library", "examples/stdlib.tensy", None),
        ("examples/index", "All examples", None, None),
    ],
}
HOME = ["Broadcasting by name", "Matching examples and forming pairs",
        "Products and gradients", "Axis names and lengths",
        "Programs and execution plans", "Further reading"]
EXAMPLES = {
    "Language and sequences": dict(gpt2="GPT-2", moe="Mixture of experts", attention="Four kinds of attention", csa="Compressed sparse attention", sequences="Padded sequences"),
    "Images and volumes": dict(unet="U-Net", unetr="UNETR", stardist="StarDist", cover="How StarDist fills a star", vit3d="3D vision transformer", patches="Sliding windows", components="Connected regions",
                               lsd="Local shape descriptors", emevals="Scores for segmentations", radiance="Splats and radiance fields"),
    "Generating and representing": dict(flow="Flow matching", diffusion="Diffusion", vae="Variational autoencoder", mae="Masked autoencoder", lejepa="LeJEPA",
                                        jem="JEM", jem2="JEM, sharing encoder streams", jem_train="A JEM training step"),
    "Training and fitting": dict(spiral="Two spirals", sweep="Eight learning rates", band="Learning-curve bands", muon="Muon and NorMuon", dqn="Deep Q-learning", gmm="Gaussian mixtures"),
    "Graphs, meshes and physics": dict(graph="Graph networks", poisson="Poisson's equation", elasticity="A rubber beam", motion="Orbits and throws", mandel="Mandelbrot"),
}
TITLES = {name: title for group in EXAMPLES.values() for name, title in group.items()} | {"stdlib": "Standard library"}
FILMS = dict(spiral="spiral", flow="flow", motion="motion", elasticity="beam", mandel="mandel", attention="attention", stardist="stardist", cover="cover")  # pictures of whole examples
GALLERY = dict(train="spiral", flow="flow", motion="motion", elements="beam", mandelbrot="mandel")  # films on the first page
# One line of the README for each page of a group
LINES = {
    "attention": "a    = softmax{t'}(q *d k{t → t'} / sqrt(q.d) if mask else -inf)",
    "per-example": "g    = for b: grad{w}(sq_err)(w, x, y)",
    "graphs": "total = for v: sum{e} x[v=src] * (dst == v)",
    "convolution": "for h' < height, w' < width: sum{kh kw c} for kh kw: x[h=h' + kh w=w' + kw] * kernel",
    "paths": "min{mid} for i j mid: first + rest",
    "small": "attention(x, qkv + down *rank up, out)",
}

KEYWORDS = set("type index for fold scan with if else assert and or not".split())
BUILTINS = set("sum mean max min prod any all argmax argmin argsort grad value_and_grad float int bool inf pi true false "
               "exp log sqrt sin cos tan tanh abs erf floor ceil round sign stopgrad".split())
TOKEN = re.compile(r"(?P<comment>#.*)|(?P<name>[^\W\d]\w*['\"]*)|(?P<number>\d[\d.]*(e-?\d+)?)|(?P<other>.)")

class Editor:
    """Talks to the language server as an editor does."""

    def __init__(self):
        self.server = subprocess.Popen([TEMP / "tensy", "lsp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.ask("initialize")

    def send(self, **message):
        body = json.dumps(message).encode()
        self.server.stdin.write(b"Content-Length: %d\r\n\r\n%s" % (len(body), body))
        self.server.stdin.flush()

    def read(self):
        size = int(self.server.stdout.readline().split(b":")[1])
        self.server.stdout.readline()
        return json.loads(self.server.stdout.read(size))

    def ask(self, method, path=ROOT, line=0, column=0):
        self.send(id=1, method=method, params=dict(textDocument=dict(uri=path.as_uri()), position=dict(line=line, character=column)))
        while (answer := self.read()).get("id") != 1:
            pass
        return answer["result"]

    ## Show the server a file and return its errors.
    def open(self, path):
        self.send(method="textDocument/didOpen", params=dict(textDocument=dict(uri=path.as_uri(), text=path.read_text())))
        while (note := self.read()).get("method") != "textDocument/publishDiagnostics" or note["params"]["uri"] != path.as_uri():
            pass
        return [d["message"] for d in note["params"]["diagnostics"]]

class Source:
    """The Tensy code of an example or a document, with what the editor knows about every name."""

    def __init__(self, editor, name):
        self.editor, self.name = editor, name
        text = (ROOT / name).read_text()
        homes = [None] * (text.count("\n") + 1)  # the example that a line of the README quotes
        if name.endswith(".md"):  # its programs become files beside the examples, on the same lines
            folder = TEMP / name.replace("/", "-")
            shutil.copytree(ROOT / "examples", folder)
            homes = quotes(text) if name == README else homes
            text = programs(text)
        self.rows, self.quoted = text.rstrip().split("\n"), {}
        self.paths = [folder / f"document{home or ''}.tensy" if name.endswith(".md") else ROOT / name for home in homes]
        for home in dict.fromkeys(homes):
            path = self.paths[homes.index(home)]
            if name.endswith(".md"):
                part = "".join(row * (h == home) + "\n" for row, h in zip(text.split("\n"), homes))
                path.write_text(part := part + (definition("index", home)[1] if home else ""))
            errors = editor.open(path)
            # The README quotes examples without everything that they use. That goes below its own lines.
            while name == README and errors and (lacking := re.match(r"unknown (?:function|type) '(\w+)'", errors[0])):
                self.quoted[path.name, lacking[1]], found = definition(lacking[1], home)
                path.write_text(part := part + found)
                errors = editor.open(path)
            assert not errors, f"{name}: {errors}"

    ## What an editor shows for a name, as code and remarks, and the place where the name is defined.
    def look(self, row, column):
        found = self.editor.ask("textDocument/hover", self.paths[row], row, column)
        if not found:
            return None
        _, code, rest = re.split(r"```\w*\n?", found["contents"]["value"], maxsplit=2)
        assert code.strip(), f"{self.name}:{row + 1}: {self.rows[row]!r} has a name without a type"
        rest = re.sub(r"\n+- ", "\n\n• ", rest.replace("`", ""))
        rest = "\n".join(" ".join(p.split()) for p in rest.split("\n\n") if p.strip())
        place = self.editor.ask("textDocument/definition", self.paths[row], row, column)
        return re.sub(r"\bma\d\d\b", "main", code.strip()), rest, place

    ## Where on the website a definition is.
    def address(self, place, name):
        path, row = Path(place["uri"].removeprefix("file://")), place["range"]["start"]["line"]
        if not path.name.startswith("document") or (path.name, name) in self.quoted:
            return f"examples/{self.quoted.get((path.name, name), path.stem)}.html#{name}"
        page = next(p for p in pages if p.source == self.name and p.first <= row < p.last)
        return f"{page.address}.html#{name}"

    ## Color some lines. Each definition gets an id, and names get their type and a link to where they are defined.
    def paint(self, first, last, page):
        out, inside = [], False
        for row in range(first, last):
            start = self.rows[row] if row < len(self.rows) else ""
            if start and start[0] not in " #)":  # hovering over an index marks it in one definition
                out.append("</span>" * inside + "<span class=d>")
                inside = True
            indent = len(start) - len(start.lstrip())  # for the rest of a line that is too long
            out.append(f"<span class=l{f' style=--i:{indent}' * (indent > 0)}>{self.line(row, page)}\n</span>")
        return "".join(out) + "</span>" * inside

    def line(self, row, page):
        return "".join(self.token(m, row, page) for m in TOKEN.finditer(self.rows[row])) if row < len(self.rows) else ""

    def token(self, m, row, page):
        text, kind = re.sub(r"^ma\d\d$", "main", m[0]), m.lastgroup
        if kind == "other":
            return escape(text)
        if kind != "name" or text in KEYWORDS:
            return f"<span class={dict(comment='cm', number='nu', name='kw')[kind]}>{escape(text)}</span>"
        found = self.look(row, m.start())
        if not found:
            return f"<span class=bi>{text}</span>" if text in BUILTINS else escape(text)
        code, rest, place = found
        b1 = code.startswith("index ")
        b2 = code.startswith(("type ", "tag "))
        b3 = code.startswith(text + "(")
        kind = "ix" if b1 else "ty" if b2 else "fn" if b3 else "va"
        tip = f'class={kind} data-h={page.tip(code, rest)}'
        if code.startswith("# "):  # the file in spiral.Net
            return f'<a href="{page.up}examples/{text}.html" {tip}>{text}</a>'
        if place and (b3 or code.startswith("type ")):
            here = place["uri"] == self.paths[row].as_uri() and place["range"]["start"]["line"] == row
            if here and m.start() == place["range"]["start"]["character"]:
                page.defines(text, code, rest)
                return f'<span id="{text}" {tip}>{text}</span>'
            return f'<a href="{page.up}{self.address(place, text)}" {tip}>{text}</a>'
        return f"<span {tip}>{escape(text)}</span>"

class Page:
    """One page of the website. The lines from first to last of its source are on it."""

    def __init__(self, address, name, source=None, first=0, last=1 << 30):
        self.address, self.name, self.source, self.first, self.last = address, name, source, first, last
        self.up = "../" * address.count("/")
        self.tips, self.heads, self.finds = [], [], []
        self.title, self.body = name, ""

    ## The number of a tooltip on this page.
    def tip(self, *text):
        if text not in self.tips:
            self.tips.append(text)
        return self.tips.index(text)

    ## Let the search find a function or type.
    def defines(self, name, code, rest):
        self.finds.append([name, code.split("\n")[0], f"{self.address}.html#{name}", rest])

## The Tensy programs of a document, with every other line empty. Each main gets its own name of the same length.
def programs(text):
    out, on, count = [], False, 9
    for line in text.split("\n"):
        if line.startswith("```"):
            on = line == "```tensy"
            count += on
        out.append(re.sub(r"\bmain\(", f"ma{count}(", line) if on and line != "```tensy" else "")
    assert count < 100, "a document has too many programs"
    return "\n".join(out) + "\n"

## For each line of the README, the example that its program quotes, or that its section quoted before.
def quotes(text):
    out, home = [], None
    examples = {p.stem: "\n" + p.read_text() for p in sorted((ROOT / "examples").glob("*.tensy")) if p.stem != "readme"}
    rows = text.split("\n")
    for i, row in enumerate(rows):
        if row.startswith("## "):
            home = None
        if row == "```tensy":
            starts = [r for r in rows[i + 1:rows.index("```", i + 1)] if r and r != "index" and r[0] not in " #)"]
            best = max(((sum(f"\n{r}\n" in code for r in starts), stem) for stem, code in examples.items()), key=lambda x: x[0], default=(0, None))
            if best[0] > 0:
                home = best[1]
        out.append(home)
    return out

## The example that defines a function or type, and the lines that do. The one at home comes first.
def definition(name, home=None):
    for path in sorted((p for p in (ROOT / "examples").glob("*.tensy") if p.stem != "readme"), key=lambda p: (p.stem != home, p.stem)):
        if found := re.search(rf"^(type )?{name}(\(.*)?\n([ )].*\n)*", path.read_text(), flags=re.M):
            return path.stem, found[0]
    assert False, f"no example defines {name}"

## The name that GitHub gives a heading in links.
def slug(title):
    return re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")

def plain(inline):
    return "".join(" " if t.type == "softbreak" else t.content for t in inline.children)

## Turn a link of a document into one on the website, or on GitHub for files that aren't here.
def link(href, page):
    if href.startswith("http"):
        return href
    path, _, part = href.partition("#")
    path = os.path.normpath(Path(page.source).parent / path) if path else page.source
    if path.endswith(".svg"):
        return f"{page.up}pictures/{Path(path).name}"
    if path == README and part:
        found = next(p for p in pages if p.source == README and part in sections[p.address])
        return f"{page.up}{found.address}.html" + (f"#{part}" if sections[found.address][0] != part else "")
    found = next((p for p in pages if p.source == path), None)
    if found:
        assert not part or part in anchors[path], f"{page.source} links to {href}, which has no such heading"
        return f"{page.up}{found.address}.html" + (f"#{part}" if part else "")
    assert (ROOT / path).exists(), f"{page.source} links to {href}, which doesn't exist"
    return f"{GITHUB}/{'tree' if (ROOT / path).is_dir() else 'blob'}/main/{path}"

markdown = MarkdownIt("commonmark").enable("table")

## The HTML of some parts of a document. A page that shows one section uses its heading as the title.
def render(tokens, page, sources):
    top = next((int(t.tag[1]) for t in tokens if t.type == "heading_open"), 1)
    blocks, out = [], []  # finished parts as (kind, HTML), and the pieces of the next one
    for i, t in enumerate(tokens):
        for x in t.children or []:
            for key in {"link_open": ["href"], "image": ["src"]}.get(x.type, []):
                x.attrSet(key, link(x.attrGet(key), page))
        if t.type == "heading_open":
            title = plain(tokens[i + 1])
            t.tag = tokens[i + 2].tag = f"h{int(t.tag[1]) - top + 1}"
            t.attrSet("id", slug(title))
            if t.tag == "h1":
                page.title = title
            else:
                page.heads.append((t.tag, slug(title), markdown.renderer.render([tokens[i + 1]], markdown.options, {})))
        if t.type == "fence":
            if t.info == "tensy":
                code = sources[page.source].paint(t.map[0] + 1, t.map[1] - 1, page)
            else:
                code = re.sub(r"(^|(?<=\s))(#.*)$", r"<span class=cm>\2</span>", escape(t.content), flags=re.M)
            out.append(f"<pre class={'tensy' if t.info == 'tensy' else 'other'}><code>{code}</code></pre>\n")
        elif t.type == "table_open":
            out.append("<div class=wide><table>")
        elif t.type == "table_close":
            out.append("</table></div>")
        else:
            out.append(markdown.renderer.render([t], markdown.options, {}))
        if t.level == 0 and t.nesting <= 0:
            blocks.append((kind(tokens, i), "".join(out)))
            out = []
    return beside(blocks)

## What the block that ends with token i is, for placing it beside others.
def kind(tokens, i):
    t = tokens[i]
    if t.type == "fence":
        return {"tensy": "code", "": "code", "text": "output"}.get(t.info, "prose")
    if t.type == "paragraph_close" and [x.type for x in tokens[i - 1].children] == ["image"]:
        return "film" if Path(tokens[i - 1].children[0].attrGet("src")).stem in FILMS.values() else "picture"
    return "title" if t.type == "heading_close" and t.tag == "h1" else "prose"

## Two columns, with the output on the right. On small screens it goes between the other two.
def columns(before, side, after=""):
    return f"<div class=beside><div class=before>{before}</div><div class=side>{side}</div><div class=after>{after}</div></div>"

## Put a film beside all that a page says, and other output beside the code before it.
def beside(blocks):
    kinds, parts = [k for k, _ in blocks], [text for _, text in blocks]
    if "film" in kinds:
        start, at = kinds.index("title") + 1, kinds.index("film")
        return "".join(parts[:start]) + columns("".join(parts[start:at]), parts[at], "".join(parts[at + 1:]))
    for i, k in enumerate(kinds):
        b1 = k == "output" and kinds[i - 1] == "code"
        b2 = k == "output" and kinds[i - 2:i] == ["code", "prose"]
        b3 = k == "picture"
        if b1 or b2 or b3:
            start = i - 2 if b2 else i - 1
            parts[start:i + 1] = [columns("".join(parts[start:i]), parts[i])] + [""] * (i - start)
    return "".join(parts)

## Split the README at its headings, into {title: tokens}. What comes first has the title "".
def split(tokens):
    parts = {"": []}
    for i, t in enumerate(tokens):
        if t.type == "heading_open" and t.tag == "h2":
            now = tokens[i + 1].content
            parts[now] = []
        parts[now if len(parts) > 1 else ""].append(t)
    return parts

## The first sentence of the comment that opens an example.
def about(name):
    comment = re.match(r"(# \S.*\n)+", (ROOT / f"examples/{name}.tensy").read_text())[0]
    text = " ".join(comment.replace("# ", "").split())
    return re.split(r"(?<!al)\.(?=\s|$)|:? https?:", text)[0] + "."

def example(page, name, sources):
    source = sources[page.source]
    page.title = TITLES[name]
    code = source.paint(0, len(source.rows), page)
    code = f"<pre class='tensy numbered'><code>{code}</code></pre>"
    if name in FILMS:
        code = columns("", f'<img src="../pictures/{FILMS[name]}.svg" alt="{escape(about(name))}">', code)
    listed = "".join(f'<a href="#{n}">{n}</a> ' for n, *_ in page.finds)
    page.body = (f"<h1>{escape(page.title)}</h1><p>{escape(about(name))}</p><p class=file>examples/{name}.tensy</p>"
                 f"<nav class=defs aria-label='In this file'>{listed}</nav>{code}")

def catalog(page):
    page.title = "Examples"
    page.body = "<h1>Examples</h1><p>The tests check and run every file here. Hover over any name to see its type, and click a function to see its definition.</p>"
    for group, names in EXAMPLES.items():
        page.heads.append(("h2", slug(group), group))
        rows = "".join(f'<li><a href="{n}.html">{escape(t)}</a> {escape(about(n))}</li>' for n, t in names.items())
        page.body += f"<h2 id={slug(group)}>{group}</h2><ul class=catalog>{rows}</ul>"

## One line of the README, by its text.
def oneline(text, page, sources):
    source = sources[README]
    row = next((i for i, r in enumerate(source.rows) if r.strip() == text), None)
    assert row is not None, f"the README has no line {text}"
    return f"<code class=tensy>{re.sub(r'  +', ' ', source.line(row, page)).strip()}</code>".replace(' id="', ' data-id="')

## A film and all programs in the README's section about it.
def showcase(address, picture, page, parts, sources, titles):
    section = next(e[3] for group in MENU.values() for e in group if e[0] == address)
    code = "".join(f"<pre class=tensy><code>{sources[README].paint(t.map[0] + 1, t.map[1] - 1, page)}</code></pre>" for t in parts[section] if t.type == "fence" and t.info == "tensy")
    image = f'<a href="{address}.html"><img src="pictures/{picture}.svg" alt="{escape(titles[address])}"></a>'
    return columns("", image, code.replace(' id="', ' data-id="'))

def home(page, parts, sources, titles):
    intro = parts[""][3:]  # without the title
    headline = plain(intro[1]).strip()
    table = next(i for i, token in enumerate(intro) if token.type == "table_open")
    lede = render(intro[3:table], page, sources)
    example = render(intro[table:], page, sources)
    links = "<p class=go><a class=main href=try.html>Install and run</a><a href=tour.html>Language tour</a></p>"
    first = columns(lede, example, links)
    films = "".join(f'<h3><a href="{a}.html">{escape(titles[a])}</a></h3>{showcase(a, picture, page, parts, sources, titles)}' for a, picture in GALLERY.items())
    norms = "".join(f"<pre class=tensy><code>{sources[README].paint(t.map[0] + 1, t.map[1] - 1, page)}</code></pre>"
                    for t in parts["Normalization over groups of axes"] if t.type == "fence" and t.info == "tensy").replace(' id="', ' data-id="')
    lines = "".join(f'<li><a href="{a}.html">{escape(titles[a])}</a>{oneline(text, page, sources)}</li>' for a, text in LINES.items())

    def section(title):
        content = render(parts[title], page, sources).replace("<h1", "<h2").replace("</h1", "</h2")
        return f"<section class=principle>{content}</section>"

    principles = "".join(section(h) for h in HOME[:-1])
    page.body = (
        f"<section class=hero><h1>{escape(headline)}</h1>{first}</section>"
        f"{principles}"
        f"<section><h2>Tensor operations</h2><p>Functions can be parameterized by the axes they reduce over. Here the <a href=\"norms.html\">four standard normalizations</a> differ only in which axes they pass to <code>znorm</code>. Hover over any name to inspect its type.</p>{norms}<ul class=lines>{lines}</ul></section>"
        f"<section class=films><h2>Worked examples</h2><p>Each program returns a sequence of tensors. The terminal displays successive slices as frames.</p>{films}</section>"
        f"{section(HOME[-1])}")
    page.title = "Tensy"

def sidebar(page):
    out = ""
    for group, entries in MENU.items():
        out += f"<h2>{group}</h2><ul>"
        for address, name, *_ in entries:
            here = page.address == address or address == "examples/index" and page.address.startswith("examples/") and page.address != "examples/stdlib"
            out += f'<li><a href="{page.up}{address}.html"{" aria-current=page" if here else ""}>{escape(name)}</a>'
            if here and page.address == address and len(page.heads) > 1:
                out += "<ul>" + "".join(f'<li><a href="#{s}">{h}</a></li>' for tag, s, h in page.heads if tag == "h2") + "</ul>"
            if here and page.address != address:
                near = next(group for group in EXAMPLES.values() if Path(page.address).name in group)
                out += "<ul>" + "".join(f'<li><a href="{n}.html"{" aria-current=true" if t == page.name else ""}>{escape(t)}</a></li>' for n, t in near.items()) + "</ul>"
            out += "</li>"
        out += "</ul>"
    return out

def write(page, order):
    at = order.index(page) if page in order else None  # the first page has no neighbors
    around = ""
    if at is not None:
        near = [("prev", order[at - 1] if at else None), ("next", order[at + 1] if at + 1 < len(order) else None)]
        around = "<nav class=around aria-label='Next pages'>" + "".join(
            f'<a rel={rel} href="{page.up}{p.address}.html"><small>{"Previous" if rel == "prev" else "Next"}</small>{escape(p.name)}</a>' for rel, p in near if p) + "</nav>"
    up, first = page.up, page.address == "index"
    body = page.body if first else f"<aside id=ui-menu><nav aria-label=Pages>{sidebar(page)}</nav></aside><article>{page.body}{around}</article>"
    title = "Tensy, a language for tensor math with named axes" if first else f"{page.title} · Tensy"
    top = "".join(f'<a href="{up}{a}.html">{n}</a>' for a, n in (("try", "Try it"), ("tour", "Tour"), ("examples/index", "Examples"), ("language", "Language"), ("speed", "Benchmarks")))
    text = (TEMPLATE.replace("{title}", escape(title)).replace("{top}", top).replace("{github}", GITHUB).replace("{site}", SITE).replace("{up}", up)
            .replace("{kind}", "home" if first else "inner").replace("{tips}", json.dumps(page.tips, ensure_ascii=False).replace("</", "<\\/")).replace("{body}", body))
    (OUT / f"{page.address}.html").write_text(text)

## What the search looks through: [name, detail, address, text].
def index():
    out = []
    for p in pages:
        address = f"{p.address}.html"
        prose = re.sub(r"<pre.*?</pre>|<img[^>]*>", " ", p.body, flags=re.S)
        parts = re.split(r'<h[23] id="?([^">]*)"?>(.*?)</h[23]>', prose, flags=re.S)
        clean = lambda text: " ".join(unescape(re.sub(r"<[^>]*>", "", re.sub(r"(?=</(p|li|td|th)>)", " ", text))).split())
        out.append([p.title, "", address, clean(parts[0])])
        out += [[clean(h), p.title, f"{address}#{s}", clean(t)] for s, h, t in zip(parts[1::3], parts[2::3], parts[3::3])]
        if p.address.startswith("examples/"):  # documents repeat some of these functions
            out += p.finds
    return out

TEMPLATE = (Path(__file__).parent / "page.html").read_text()
pages, sections, anchors = [], {}, {}

def main():
    subprocess.run(["go", "-C", "go", "build", "-o", TEMP / "tensy", "./cmd/tensy"], cwd=ROOT, check=True, env={**os.environ, "GOROOT": ""})
    missing = {p.stem for p in (ROOT / "examples").glob("*.tensy")} ^ set(TITLES) ^ {"readme"}
    assert not missing, f"list these examples in EXAMPLES, or remove them: {missing}"

    editor = Editor()
    parsed = {name: markdown.parse((ROOT / name).read_text()) for name in (README, TOUR, GRAMMAR, PLAN, EDITOR, "vscode/README.md")}
    parts = split(parsed[README])
    shown = [e[3] for group in MENU.values() for e in group if e[2] == README]
    assert sorted(shown + HOME) == sorted(k for k in parts if k), f"list these sections of the README in MENU, or remove them: {set(shown + HOME) ^ set(parts)}"
    for name, tokens in parsed.items():
        anchors[name] = [slug(plain(tokens[i + 1])) for i, t in enumerate(tokens) if t.type == "heading_open"]
    lines = {title: (tokens[0].map[0], max(t.map[1] for t in tokens if t.map)) for title, tokens in parts.items()}

    order = []
    for address, name, source, section in (e for group in MENU.values() for e in group):
        order.append(Page(address, name, source, *(lines[section] if section else ())))
        if section:
            sections[address] = [slug(plain(t)) for i, t in enumerate(parts[section]) if i and parts[section][i - 1].type == "heading_open"]
    first = Page("index", "Home", README, 0, lines[HOME[-2]][1])
    sections["index"] = [slug(h) for h in HOME]
    pages.extend([first, *order, *(Page(f"examples/{n}", t, f"examples/{n}.tensy") for n, t in TITLES.items() if n != "stdlib")])
    sources = {name: Source(editor, name) for name in dict.fromkeys(p.source for p in pages if p.source)}

    chosen = {e[0]: e[3] for group in MENU.values() for e in group}
    for p in pages[1:]:
        if p.address == "examples/index":
            catalog(p)
        elif p.address.startswith("examples/"):
            example(p, Path(p.source).stem, sources)
        else:
            p.body = render(parts[chosen[p.address]] if chosen[p.address] else parsed[p.source], p, sources)
    home(first, parts, sources, {p.address: p.title for p in pages})

    for folder in ("examples", "pictures"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    others = [p for p in pages[1:] if p not in order]
    for p in pages:
        write(p, order if p in order else others)
    for name in ("style.css", "site.js", "card.png"):
        shutil.copy(ROOT / "site" / name, OUT)
    for picture in (ROOT / "docs/pictures").glob("*.svg"):
        shutil.copy(picture, OUT / "pictures")
    (OUT / "search.js").write_text("const FOUND = " + json.dumps(index(), ensure_ascii=False) + "\n")
    print(f"_site: {len(pages)} pages, {sum(len(p.tips) for p in pages)} types")

if __name__ == "__main__":
    main()
