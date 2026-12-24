"""Tests for Tensy lexer and parser."""

import glob
import re
import unittest
from dataclasses import fields, is_dataclass

from tensy import ast as A
from tensy.infer import analyze
from tensy.lexer import tokenize
from tensy.parser import parse

## The program without source positions.
def meaning(node):
    if is_dataclass(node):
        return type(node), [meaning(getattr(node, f.name)) for f in fields(node) if "span" not in f.name]
    return [meaning(n) for n in node] if isinstance(node, (list, tuple)) else node


class TestLexerAndParser(unittest.TestCase):
    def test_contraction_vs_multiply(self):
        # Space before `*` and no space after -> contraction
        toks, errs = tokenize("z = q *d k\n")
        self.assertEqual(errs, [])
        self.assertTrue(any(t.kind == "CONTRACT" and t.value == "d" for t in toks))

        # Multi-axis contraction `*{h c}`
        toks, errs = tokenize("o = a *{h c} u\n")
        self.assertEqual(errs, [])
        self.assertTrue(any(t.kind == "CONTRACT" and t.value == "h c" for t in toks))

        # No space before `*` -> binary multiply (`2*min(x)`)
        toks, errs = tokenize("y = 2*min(x)\n")
        self.assertEqual(errs, [])
        self.assertFalse(any(t.kind == "CONTRACT" for t in toks))
        self.assertTrue(any(t.kind == "STAR" for t in toks))

    def test_one_space_keeps_the_meaning_or_is_an_error(self):
        src = """g(x[i ...], w[i]) = sum{i} (x * w) * 2 - (max{i} x) ^ 2
f(x[a b], w[b k], n : int) -> [a' k]
    y = x *b w + (sum{b} x)
    z = g{b}(x, for b. |b| - b) / -n
    r = x{b'=b}[a=n % a] *{b'} w{b'=b}
    (y + z + r if not (y > 0 and z < 1) else 2*y){a'=a}
"""
        want = meaning(parse(src)[0].stmts)
        self.assertEqual([d.message for d in analyze([("a", src)]).diags], [])
        for m in re.finditer(r"(?<=\S) (?=\S)|(?<=\S)(?=\S)", src):
            a, b = m.span()
            edited = src[:a] + ("" if b > a else " ") + src[b:]
            # Joining or splitting a name is a different name, not a different grammar.
            if re.fullmatch(r"[\w']{2}", src[a - 1] + src[b]):
                continue
            program, errors = parse(edited)
            if not errors and meaning(program.stmts) != want:
                self.assertTrue(analyze([("a", edited)]).diags, repr(src[max(0, a - 12):b + 12]))

    def test_unicode_equivalents(self):
        src = "b : int\nsoftmax(x[i ...]) = exp(x) / Σ_i exp(x)\n"
        prog, errs = parse(src)
        self.assertEqual(errs, [])
        self.assertIsInstance(prog.stmts[0], A.DomainDecl)
        self.assertIsInstance(prog.stmts[1], A.FuncDef)

    def test_types_aliases_and_ragged(self):
        src = """A := float
x : [32]float
y : [l alpha ; a b c]float
u v : [n]A
"""
        prog, errs = parse(src)
        self.assertEqual(errs, [])
        self.assertEqual(len(prog.stmts), 4)
        ragged = prog.stmts[2]
        self.assertIsInstance(ragged, A.TypeDecl)
        assert isinstance(ragged, A.TypeDecl) and ragged.type_expr.shape is not None
        self.assertEqual(len(ragged.type_expr.shape.groups), 2)

    def test_axis_ops_and_dim_bind_disambiguation(self):
        src = """y = softmax{t}(x)
z = concat{tok reg -> a}(h0, rg)
p = sincos{-> dim}(gz, gy, gx)
r = x{new=old}
f = y{e=(f g)}
u = y{(h i)=j : h < 5}
"""
        prog, errs = parse(src)
        self.assertEqual(errs, [])
        # First 3 are CallExpr(DimBind(...))
        for idx in (0, 1, 2):
            stmt = prog.stmts[idx]
            self.assertIsInstance(stmt, A.AssignStmt)
            assert isinstance(stmt, A.AssignStmt)
            self.assertIsInstance(stmt.value, A.CallExpr)
            assert isinstance(stmt.value, A.CallExpr)
            self.assertIsInstance(stmt.value.callee, A.DimBind)
        # Last 3 are AxisOp
        for idx in (3, 4, 5):
            stmt = prog.stmts[idx]
            assert isinstance(stmt, A.AssignStmt)
            self.assertIsInstance(stmt.value, A.AxisOp)
        u_stmt = prog.stmts[5]
        assert isinstance(u_stmt, A.AssignStmt) and isinstance(u_stmt.value, A.AxisOp)
        self.assertIsNotNone(u_stmt.value.constraint)

    def test_indexing_forms(self):
        prog, errs = parse("x1 = x[a=3 b=10]\nx2 = x[(gz gy gx) = ti]\nx3 = x[a = tok]\n")
        self.assertEqual(errs, [])
        self.assertEqual(len(prog.stmts), 3)
        for item in ("a=3 b<10", "a%3 == 0", "evens", "3", "a"):
            _, errs = parse(f"y = x[{item}]\n")
            self.assertEqual([e.message.split(",")[0] for e in errs], ["name the index to select"], item)
        for expr in ("x@[3]", "@softmax(x)"):
            self.assertTrue(parse(f"y = {expr}\n")[1], expr)

    def test_error_recovery_reports_multiple_errors(self):
        src = """a = 1 +
b = 2
c = )
"""
        prog, errs = parse(src)
        self.assertGreaterEqual(len(errs), 2)
        # Middle valid statement still parsed!
        self.assertTrue(any(isinstance(s, A.AssignStmt) and isinstance(s.target, A.Name) and s.target.id == "b" for s in prog.stmts))

    def test_function_header_multiline_vs_inline(self):
        src = """relu(x[...]) = x if x > 0 else 0

softmax(x[i ...])
    ex = exp(x - max{i} x)
    ex / sum{i} ex

up(x[o c ...]) -> [q c ...]
    q = o * 2
    x[o = q // 2]
"""
        prog, errs = parse(src)
        self.assertEqual(errs, [])
        self.assertEqual([s.name for s in prog.stmts if isinstance(s, A.FuncDef)], ["relu", "softmax", "up"])

        # Trailing `=` on a multi-line function header is rejected (with graceful recovery)
        bad = """f(x[i]) =
    x + 1
"""
        prog_bad, errs_bad = parse(bad)
        self.assertEqual(len(errs_bad), 1)
        self.assertIn("multi-line function headers do not take '='", errs_bad[0].message)
        self.assertEqual(len(prog_bad.stmts), 1)

    def test_unified_named_dim_binds_ravel_and_log(self):
        src = """y1 = dconv{p=o}(x, k)
y2 = concat{p=e q=d -> r}(s, t)
f1 = x{tok=ravel(gz gy gx)}
f2 = x{q=(gz gy)}
log ls = log(x) if s % 100 == 0
log y1
"""
        prog, errs = parse(src)
        self.assertEqual(errs, [])
        # Named dim bind on call
        s0 = prog.stmts[0]
        assert isinstance(s0, A.AssignStmt) and isinstance(s0.value, A.CallExpr) and isinstance(s0.value.callee, A.DimBind)
        self.assertEqual([(k, v.name) for k, v in s0.value.callee.named_dims], [("p", "o")])
        # Named dim bind + arrow
        s1 = prog.stmts[1]
        assert isinstance(s1, A.AssignStmt) and isinstance(s1.value, A.CallExpr) and isinstance(s1.value.callee, A.DimBind)
        self.assertEqual([(k, v.name) for k, v in s1.value.callee.named_dims], [("p", "e"), ("q", "d")])
        self.assertEqual([d.name for d in (s1.value.callee.out_dims or [])], ["r"])
        # Explicit ravel vs group nickname
        s2 = prog.stmts[2]
        assert isinstance(s2, A.AssignStmt) and isinstance(s2.value, A.AxisOp)
        self.assertEqual(s2.value.ops[0].mode, "ravel")
        s3 = prog.stmts[3]
        assert isinstance(s3, A.AssignStmt) and isinstance(s3.value, A.AxisOp)
        self.assertEqual(s3.value.ops[0].mode, "group")
        # Contextual log statement vs math log(x)
        s4 = prog.stmts[4]
        assert isinstance(s4, A.LogStmt)
        self.assertEqual(s4.name, "ls")
        assert isinstance(s4.value, A.CallExpr) and isinstance(s4.value.callee, A.Name) and s4.value.callee.id == "log"
        self.assertIsNotNone(s4.cond)
        s5 = prog.stmts[5]
        assert isinstance(s5, A.LogStmt)
        self.assertEqual(s5.name, "y1")
        self.assertIsNone(s5.value)

    def test_all_example_files_parse_cleanly(self):
        paths = sorted(glob.glob("examples/*.tensy"))
        self.assertGreaterEqual(len(paths), 4)
        for path in paths:
            with open(path, encoding="utf-8") as fh:
                _, errs = parse(fh.read(), path)
            self.assertEqual(errs, [], f"parse errors in {path}: {errs}")


if __name__ == "__main__":
    unittest.main()
