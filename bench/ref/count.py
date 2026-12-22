"""Count the code in a Tensy markdown file or a Python file:

    python bench/count.py FILE...            # totals
    python bench/count.py --split FILE...    # by part

Lines are non-blank code lines, tokens are whitespace-separated words on
those lines, and characters are the non-space characters on them.
Comments, docstrings and Python imports are left out of all three, and
characters ignore the spaces used for alignment.

With --split, each file is cut into the same parts on both sides:

- building blocks: the first code block of a Tensy file; in Python,
  everything before the `# ---- model` line;
- types: record type definitions (Tensy only: Python uses dicts);
- model: the rest;
- backward: hand-written `*_bwd` functions (Python only: Tensy uses grad).

and every line has a kind:

- work: lines that compute something, the ones you have to study;
- signatures: function headers with no computation on them (a Python
  `def`, a Tensy header whose body is on the lines below);
- declarations: domains, sizes, types, tensor declarations, asserts,
  constants, the `library` marker; in Python, module-level setup and
  the bodies of PyTorch `__init__` methods, which declare parameters
  as Tensy's record types do. An `nn.Sequential(...)` there composes
  layers into a computation, so its lines count as work.

A Tensy function written on one line, `relu(x) = x * (x > 0)`, is one
work line. Its Python twin is a signature and a work line.

In Python, a `# ---...--- tests` line or `if __name__` ends the count.
"""
import ast
import sys


def tensy_kinds(path):
    """0-based line number -> 'signature' or 'declaration'; the rest of
    the code lines are work."""
    sys.path.insert(0, __import__("os").path.dirname(
        __import__("os").path.dirname(__import__("os").path.abspath(
            __file__))))
    from tensy import ast as A
    from tensy.checker import walk
    from tensy.cli import load_blocks
    from tensy.parser import parse
    kinds = {}
    decl = (A.DomainDecl, A.TypeDef, A.TensorDecl, A.Assert, A.Unord,
            A.Library, A.Signature)
    for lines, line0 in load_blocks(path):
        prog, _ = parse(lines, line0)
        for st in walk(prog.stmts):
            rng = range(st.line - 1, (st.end_line or st.line))
            if isinstance(st, decl):
                kind = "declaration"
            elif isinstance(st, A.FuncDef):
                for k in rng:
                    kinds[k] = "signature"
                if st.body_in_header:
                    kinds[rng[-1]] = "work"
                continue
            elif isinstance(st, A.Def) and (
                    isinstance(st.target, A.Size) or
                    (isinstance(st.target, A.Name) and
                     st.target.id[:1].isupper() and
                     not isinstance(st.value, A.BraceRef)) or
                    (isinstance(st.target, A.Name) and
                     isinstance(st.value, A.Num) and st.indent == 0)):
                kind = "declaration"
            else:
                continue
            for k in rng:
                kinds.setdefault(k, kind)
    return kinds


def tensy_parts(path):
    parts = {"building blocks": [], "types": [], "model": []}
    inside, block, in_type = False, -1, False
    kinds = tensy_kinds(path)
    for k, ln in enumerate(open(path, encoding="utf-8")):
        if ln.startswith("```"):
            inside = not inside
            if inside:
                block += 1
            continue
        if not inside:
            continue
        code = ln.split("#")[0].rstrip()
        if not code.strip():
            continue
        if code.startswith("type "):
            in_type = True
        elif not code.startswith(" "):
            in_type = False
        item = (code, kinds.get(k, "work"))
        if in_type:
            parts["types"].append(item)
        elif block == 0:
            parts["building blocks"].append(item)
        else:
            parts["model"].append(item)
    return parts


def python_parts(path):
    src = open(path, encoding="utf-8").read()
    lines = src.split("\n")
    skip = set()                    # docstring lines
    tree = ast.parse(src)
    for node in [tree] + [n for n in ast.walk(tree) if isinstance(
            n, (ast.FunctionDef, ast.ClassDef))]:
        body = getattr(node, "body", [])
        if body and isinstance(body[0], ast.Expr) and \
                isinstance(getattr(body[0], "value", None), ast.Constant) \
                and isinstance(body[0].value.value, str):
            skip |= set(range(body[0].lineno - 1, body[0].end_lineno))
    bwd, body, sig, init = set(), set(), set(), set()

    def func(n, in_class=False):
        first = n.body[0].lineno - 1
        sig.update(range(n.lineno - 1, first))
        rest = set(range(first, n.end_lineno))
        if in_class and n.name == "__init__":
            init.update(rest)       # parameters: PyTorch's record types
            for c in ast.walk(n):   # but nn.Sequential(...) composes work
                if isinstance(c, ast.Call) and \
                        getattr(c.func, "attr", "") == "Sequential":
                    init.difference_update(range(c.lineno - 1,
                                                 c.end_lineno))
                    body.update(range(c.lineno - 1, c.end_lineno))
        else:
            body.update(rest)
    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            func(n)
            if n.name.endswith("_bwd"):
                bwd |= set(range(n.lineno - 1, n.end_lineno))
        elif isinstance(n, ast.ClassDef):
            sig.update(range(n.lineno - 1, n.body[0].lineno - 1))
            for m in n.body:
                if isinstance(m, ast.FunctionDef):
                    func(m, in_class=True)
    parts = {"building blocks": [], "model": [], "backward": []}
    where = "building blocks"
    for k, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("# ---") and s.endswith("tests") or \
                s.startswith("if __name__"):
            break
        if s.startswith("# ---- model"):
            where = "model"
        if k in skip:
            continue
        code = ln.split("#")[0].rstrip()
        if not code.strip() or code.startswith(("import ", "from ")):
            continue
        kind = "signature" if k in sig else \
            "work" if k in body and k not in init else "declaration"
        parts["backward" if k in bwd else where].append((code, kind))
    return parts


def size(items):
    lines = [x if isinstance(x, str) else x[0] for x in items]
    return (len(lines), sum(len(x.split()) for x in lines),
            sum(len("".join(x.split())) for x in lines))


KINDS = ("work", "signature", "declaration")


def by_kind(items):
    return {k: size([x for x in items if x[1] == k]) for k in KINDS}


def parts(path):
    return python_parts(path) if path.endswith(".py") else tensy_parts(path)


if __name__ == "__main__":
    split = "--split" in sys.argv
    for p in [a for a in sys.argv[1:] if a != "--split"]:
        ps = parts(p)
        every = [x for v in ps.values() for x in v]
        n, t, c = size(every)
        w = by_kind(every)["work"]
        print(f"{p}: {n} lines, {t} tokens, {c} characters; "
              f"work {w[0]} lines, {w[2]} characters")
        if split:
            for name, v in ps.items():
                if not v:
                    continue
                kk = by_kind(v)
                desc = ", ".join(f"{k} {kk[k][0]} ({kk[k][2]})"
                                 for k in KINDS if kk[k][0])
                print(f"    {name}: {desc}")
