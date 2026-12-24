"""Lexical coordinate scopes, numeric extents and references."""
import unittest

import numpy as np

from tensy import jaxshim
from tensy.infer import analyze
from tensy.tojax import JaxCompiler


def analyze_binders(source):
    return analyze([("binders.tensy", source)])


class TestBinders(unittest.TestCase):
    def compile(self, src):
        analysis = analyze_binders(src)
        self.assertEqual(analysis.diags, [])
        ns = {}
        with jaxshim.installed():
            exec(JaxCompiler(analysis).compile(), ns)
        return analysis.funcs, ns

    def test_lexical_scope(self):
        src = """f(x[i]) = x + i
g(x[i]) = for i. x + i
h(x[i]) = for k in i. k / i
repeat(x[i]) = for i. x[i=0]
"""
        funcs, ns = self.compile(src)
        x = np.array([4., 9., 1.])
        np.testing.assert_array_equal(ns["f"](x), x + 3)
        np.testing.assert_array_equal(ns["g"](x), x + np.arange(3))
        np.testing.assert_allclose(ns["h"](x), np.arange(3)/3)
        self.assertEqual(funcs["h"].return_shape.axes, ("i",))
        np.testing.assert_array_equal(ns["repeat"](x), [4., 4., 4.])
        # Ordinary files use the same lexical scopes.
        normal = analyze([("normal.tensy", "f(x[i]) = i\n")])
        self.assertEqual(normal.funcs["f"].return_shape.axes, ())
        self.assertEqual(analyze_binders("f(x[i]) = i\n").funcs["f"].return_shape.axes, ())

    def test_comprehension_block(self):
        funcs, ns = self.compile("""windows(x : [p ...]int, k : int, fill : int) → [p k ...]int
    for p k.
        q = p + k - |k| // 2
        inside = 0 ≤ q < |p|
        x[p=q] if inside else fill
""")
        self.assertNotIn("q", funcs["windows"].local_shapes)
        for x in (np.arange(4), np.arange(8).reshape(4, 2)):
            pad = np.full_like(x[:1], -1)
            padded = np.concatenate([pad, x, pad])
            expected = np.stack([padded[i:i + 3] for i in range(4)])
            np.testing.assert_array_equal(ns["windows"](x, 3, -1), expected)

    def test_local_result_lengths(self):
        funcs, ns = self.compile("""trim(x[p]) → [p']
    p' = p - 1
    for p'. x[p=p']
size(x[p])
    y = trim(x)
    p, p'
named(x[p])
    y = trim{→ q}(x)
    q
pair(x[p]) = trim(x), x
unpack(x[p])
    y, z = pair(x)
    p'
walk(x[p])
    y = trim(x)
    for p'. p' + |p'|
""")
        self.assertEqual(funcs["size"].return_shape.format(), "(int, int)")
        self.assertEqual(funcs["unpack"].return_shape.format(), "int")
        for n in (1, 5):
            x = np.zeros(n)
            self.assertEqual(ns["size"](x), (n, n - 1))
            self.assertEqual(ns["named"](x), n - 1)
            self.assertEqual(ns["unpack"](x), n - 1)
            np.testing.assert_array_equal(ns["walk"](x), np.arange(n - 1) + n - 1)

    def test_exclusive_scan(self):
        _, ns = self.compile("""prefix(x[i])
    scan i exclusive with acc = 4.0
        acc + x
""")
        for n in (0, 1, 3):
            x = np.arange(1., n + 1)
            before, final = ns["prefix"](x)
            np.testing.assert_array_equal(before, 4 + np.cumsum(x) - x)
            self.assertEqual(final, 4 + x.sum())

    def test_reverse_fold(self):
        _, ns = self.compile("""digits(x[i])
    for i in reverse with acc = 0
        10 * acc + x + i
""")
        self.assertEqual(ns["digits"](np.array([1, 3, 5])), 741)
        self.assertEqual(ns["digits"](np.array([])), 0)

    def test_axes_and_reductions(self):
        funcs, ns = self.compile("""tile(x[i j]) = for j i. i
nested(x[i j]) = for i. (for j. j)
mask(x[i j]) = for i j. j ≤ i
count(x[i j]) = sum{j} 1
repeat(x[i j], v[d]) = for j i. v
""")
        self.assertEqual(funcs["repeat"].return_shape.axes, ("j", "i", "d"))
        for i, j in ((2, 3), (3, 3), (0, 2), (2, 0)):
            x = np.empty((i, j))
            np.testing.assert_array_equal(ns["tile"](x), np.indices((j, i))[1])
            np.testing.assert_array_equal(ns["nested"](x), np.indices((i, j))[1])
            np.testing.assert_array_equal(ns["mask"](x), np.tri(i, j, dtype=bool))
            self.assertEqual(ns["count"](x), j)
            v = np.arange(4)
            np.testing.assert_array_equal(ns["repeat"](x, v), np.broadcast_to(v, (j, i, 4)))

    def test_dependent_axes(self):
        funcs, ns = self.compile("""spread(x[b t], bias[b])
    t : [b]int
    for t. bias
count(x[b t])
    t : [b]int
    sum{t} 1
""")
        self.assertEqual(funcs["spread"].return_shape.axes, ("b", "t"))
        self.assertEqual(funcs["count"].return_shape.axes, ("b",))
        lengths = [2, 0, 3]
        rows = ns["pack_rows"](lengths)
        x = np.empty(sum(lengths))
        y = ns["spread"](x, np.array([10, 20, 30]), _rows=rows)
        np.testing.assert_array_equal(y, [10, 10, 30, 30, 30])
        np.testing.assert_array_equal(ns["count"](x, _rows=rows), lengths)

    def test_indexed_definition_equivalence(self):
        for axes, body in [
            ("i j", "i^2 - 2 * j + 3"),
            ("j i", "i == j"),
            ("j", "x"),
            ("i", "0"),
            ("i", "x[i=i-1] if i > 0 else 0"),
            ("i", "sum{j} (x * j)"),
        ]:
            with self.subTest(axes=axes, body=body):
                template = "f(x[i j])\n    {}\n    y + i\n"
                left = analyze_binders(template.format(f"y[{axes}] = {body}"))
                right = analyze_binders(template.format(f"y = for {axes}. {body}"))
                self.assertEqual(left.diags, [])
                self.assertEqual(right.diags, [])
                self.assertEqual(left.funcs["f"].local_shapes, right.funcs["f"].local_shapes)
                self.assertEqual(JaxCompiler(left).compile(), JaxCompiler(right).compile())

    def test_indexed_definition_scope_and_layout(self):
        funcs, ns = self.compile("""short(x[b p1 c1], skip[b p0 c0])
    up[p0] = x[p1=p0 // 2] if p0 < 2 * p1 else 0
    up + p0
full(x[b p1 c1], skip[b p0 c0])
    up[b p0 c1] = x[p1=p0 // 2] if p0 < 2 * p1 else 0
    up + p0
""")
        self.assertEqual(funcs["short"].local_shapes["up"].axes, ("p0", "b", "c1"))
        self.assertEqual(funcs["full"].local_shapes["up"].axes, ("b", "p0", "c1"))
        x = np.arange(12.).reshape(2, 2, 3)
        skip = np.zeros((2, 5, 4))
        expected = np.pad(np.repeat(x, 2, axis=1), ((0, 0), (0, 1), (0, 0))) + 5
        np.testing.assert_array_equal(ns["short"](x, skip), expected.transpose(1, 0, 2))
        np.testing.assert_array_equal(ns["full"](x, skip), expected)

    def test_invalid_indexed_definitions(self):
        for lhs in ("y[i=1]", "y[0]", "y[i+1]", "y[]", "y[i i]", "y[i][j]", "y[z]"):
            with self.subTest(lhs=lhs):
                result = analyze_binders(f"f(x[i j])\n    {lhs} = 0\n    y\n")
                self.assertTrue(result.diags)
        result = analyze_binders("""f(x[t])
    prev[t] = next[t=t-1] if t > 0 else 0
    next = prev + x
    next
""")
        self.assertTrue(any("scan" in d.message for d in result.diags))

    def test_invalid_binders(self):
        for expr, expected in [
            ("for z. 0", "unknown extent"),
            ("for i i. 0", "merge independent indices"),
            ("for i. (for i. 1)", "already bound"),
            ("for i. sum{i} x", "already bound"),
            ("for j in i. j", "alias hides"),
        ]:
            with self.subTest(expr=expr):
                result = analyze_binders(f"f(x[i j]) = {expr}\n")
                self.assertTrue(any(expected in d.message for d in result.diags), result.diags)

    def test_typed_bindings(self):
        funcs, ns = self.compile("""type Batch int
type Time int
b : Batch = 3
t : [b]Time = [1 14 9]
u : [3]&t = [0, 2, 1]
refs() = u
lengths() = t
grid()
    i : int = 3
    j = 2
    for i j. i^2 - 2 * j + 3
local()
    n = 3
    m : [n]int = [1 14 9]
    pick : [n]&m = [0 2 1]
    pick
""")
        self.assertEqual(funcs["lengths"].return_shape.elem, "Time")
        self.assertEqual(funcs["refs"].return_shape.axes, ("b",))
        self.assertEqual(funcs["refs"].return_shape.elem, "&t")
        for fn in ("refs", "local"):
            value = ns[fn]()
            self.assertTrue(np.issubdtype(value.dtype, np.signedinteger))
            np.testing.assert_array_equal(value, [0, 2, 1])
        np.testing.assert_array_equal(ns["lengths"](), [1, 14, 9])
        np.testing.assert_array_equal(ns["grid"](), [[3, 1], [4, 2], [7, 5]])

    def test_bad_literals(self):
        for declaration in ["u : [b]&t = [0 14 1]", "u : [3]&t = [0 -1 0]",
                            "u : [b]&t = [0 2]", "u : [c]&t = [0 2 1]",
                            "u : [2]&t = [0 2 1]", "k : int = 9223372036854775808", "k : int = -1; for k. k",
                            "k : int = 1.5", "type K Unknown", "v : [b]int = [1 -2 300]; for v. v"]:
            with self.subTest(declaration=declaration):
                result = analyze_binders("b = 3; c = 3; t : [b]int = [1 14 9]; " + declaration + "\n")
                self.assertTrue(result.diags)

    def test_literal_ragged_layout(self):
        from pathlib import Path
        source = (Path(__file__).resolve().parents[1] / "examples/numeric.tensy").read_text()
        _, ns = self.compile(source)
        np.testing.assert_array_equal(ns["time_pick"](np.arange(24)), [0, 3, 16])
        np.testing.assert_array_equal(ns["time_coordinates"](),
                                      np.concatenate([np.arange(n) for n in [1, 14, 9]]))
        np.testing.assert_array_equal(ns["time_lengths"](), [1, 14, 9])

    def test_repeated_operand(self):
        _, ns = self.compile("f(x[i], z) = sum{i} z\n")
        self.assertEqual(ns["f"](np.empty(3), 4), 12)

    def test_global_grid(self):
        _, ns = self.compile("i = 3; j = 2; y = for i j. i^2 - 2 * j + 3\n")
        np.testing.assert_array_equal(ns["y"], [[3, 1], [4, 2], [7, 5]])
