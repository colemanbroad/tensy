"""Packed DAG execution against explicit unpadded loop nests."""

from itertools import permutations
from pathlib import Path
import unittest

import numpy as np

from tensy import jaxshim
from tensy.infer import analyze
from tensy.packed import _pack_dag
from tensy.tojax import CompileError, JaxCompiler, PackedTensor


SOURCE = (Path(__file__).resolve().parents[1] / "examples/diamond.tensy").read_text()
DIAMOND = dict(b="a", c="a", d=("b", "c"))


def compile_module(src):
    analysis = analyze([("test.tensy", src)])
    if analysis.diags:
        raise AssertionError(analysis.diags)
    with jaxshim.installed():
        return JaxCompiler(analysis).load()


class TestDiamond(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = compile_module(SOURCE)

    def test_specialization(self):
        left = self.ns["diamond_left"]
        entry = left.specialize(DIAMOND)
        self.assertIs(entry, left.specialize(dict(d=("c", "a", "b"), c="a", b="a")))
        with self.assertRaisesRegex(CompileError, "cycle"):
            left.specialize(dict(b="c", c="b"))
        with self.assertRaisesRegex(CompileError, "requires parent 'c'"):
            left.specialize(dict(b="c"))
        # With only b varying over a, c and d remain dense dimensions.
        rows = left.specialize(dict(b="a"))
        x = np.arange(12.).reshape(3, 2, 2)
        layout = rows.pack(dict(a=2, b=[2, 1]))
        np.testing.assert_array_equal(rows(x, _layout=layout), x.sum((1, 2)))
        np.testing.assert_array_equal(left(x[None]), x.sum((1, 2))[None])

    def test_both_orders(self):
        rng = np.random.default_rng(17)
        cases = [
            ([2, 3], [3, 2], [3, 1, 2, 1, 4, 2, 2, 4, 1, 3, 2, 1]),
            ([0, 2, 1], [2, 0, 3], [1, 0, 2]),
            ([1, 2], [2, 1], [0, 0, 0, 0]),
            ([0], [0], []),
            ([], [], []),
        ]
        for _ in range(10):
            b, c = rng.integers(0, 5, (2, 4))
            cases.append((b, c, rng.integers(0, 6, b @ c)))
        for b, c, d in cases:
            ab = [(i, j) for i, width in enumerate(b) for j in range(width)]
            ac = [(i, k) for i, width in enumerate(c) for k in range(width)]
            abc = [(i, j, k) for i, j in ab for k in range(c[i])]
            values = {cell: rng.normal(size=n) for cell, n in zip(abc, d)}
            left = dict(zip(ab, rng.normal(size=len(ab))))
            right = dict(zip(ac, rng.normal(size=len(ac))))
            lsum, rsum = dict.fromkeys(ab, 0.), dict.fromkeys(ac, 0.)
            for (i, j, k), data in values.items():
                for x in data:
                    lsum[i, j] += x
                    rsum[i, k] += x
            for order in ("abcd", "acbd"):
                cells = abc if order == "abcd" else [(i, j, k) for i, k in ac for j in range(b[i])]
                lengths = dict(a=len(b), b=b, c=c, d=[len(values[t]) for t in cells])
                flat = np.array([x for t in cells for x in values[t]])
                mix = [left[i, j] * lsum[i, j] + right[i, k] * rsum[i, k] for i, j, k in cells]
                expected = dict(left=list(lsum.values()), right=list(rsum.values()),
                                cells=[sum(values[t]) for t in cells], mix=mix)
                x = PackedTensor(flat, lengths, DIAMOND, order)
                for suffix, ref in expected.items():
                    with self.subTest(order=order, function=suffix, lengths=lengths):
                        name = "diamond_" + suffix
                        extra = [np.array(list(w.values())) for w in (left, right)] if suffix == "mix" else []
                        actual = self.ns[name](x, *extra).values
                        np.testing.assert_allclose(actual, ref, atol=1e-12)

    def test_composition(self):
        ns = compile_module(SOURCE + "finish(x[a b]) = sum{b} x\n")
        lengths = dict(a=2, b=[2, 1], c=[1, 1], d=[1, 0, 2])
        x = PackedTensor(np.arange(3.), lengths, DIAMOND)
        left = ns["diamond_left"](x)
        self.assertEqual(left.parents, {"b": ("a",)})
        np.testing.assert_array_equal(ns["finish"](left), [0, 3])
        y = x.with_values(np.ones(3))
        np.testing.assert_array_equal(ns["finish"](ns["diamond_left"](y)), [1, 2])
        right = ns["diamond_right"](x)
        np.testing.assert_array_equal(ns["diamond_mix"](x, left, right).values, [0, 0, 18])
        different = PackedTensor(left.values, dict(a=2, b=[1, 2]), dict(b="a"))
        with self.assertRaisesRegex(ValueError, "disagree"):
            ns["diamond_mix"](x, different, right)

    def test_independent_branches(self):
        left = PackedTensor(np.array([2., 3., 4.]), dict(a=3, b=[2, 0, 1]), dict(b="a"))
        right = PackedTensor(np.array([5., 7., 11., 13.]), dict(a=3, c=[1, 1, 2]), dict(c="a"))
        pairs = self.ns["diamond_pairs"](right=right, left=left)
        self.assertEqual(pairs.order, tuple("abc"))
        self.assertEqual(pairs.parents, {"b": ("a",), "c": ("a",)})
        np.testing.assert_array_equal(pairs.values, [10, 15, 44, 52])
        ns = compile_module("total(x[a b c]) = sum{b} x\n")
        np.testing.assert_array_equal(ns["total"](pairs).values, [25, 0, 44, 52])

    def test_traversal_constraints(self):
        ns = compile_module("""join(x[a b c], y[a c d], z[a b d]) = x + y + z
add(x[a b c], y[a b c]) = x + y
""")
        def tensor(order, parents):
            lengths = {a: [1] if a in parents else 1 for a in order}
            return PackedTensor(np.ones(1), lengths, parents, order)

        x = tensor("abc", dict(b="a", c="a"))
        y = tensor("adc", dict(c="a", d="a"))
        z = tensor("adb", dict(b="a", d="a"))
        # The first two orders leave b and d unrelated. Only z orders them.
        self.assertEqual(ns["join"](x, y, z).order, tuple("adbc"))
        with self.assertRaisesRegex(ValueError, "traversal"):
            ns["join"](x, tensor("acd", dict(c="a", d="a")), z)
        with self.assertRaisesRegex(ValueError, "parents of 'c'"):
            ns["add"](x, tensor("abc", dict(b="a", c="b")))

    def test_substitution(self):
        b, c = [2, 1, 3], [3, 0, 2]
        cells = [(i, j, k) for i in range(3) for j in range(b[i]) for k in range(c[i])]
        data = {t: list(range(10 * n, 10 * n + n % 4)) for n, t in enumerate(cells)}
        pick, branch = [2, 1, 2, 0], [1, 0, 2]
        for order in ("abcd", "acbd"):
            traversal = cells if order == "abcd" else sorted(cells, key=lambda t: (t[0], t[2], t[1]))
            lengths = dict(a=3, b=b, c=c, d=[len(data[t]) for t in traversal])
            x = np.array([x for t in traversal for x in data[t]])
            x = PackedTensor(x, lengths, DIAMOND, order)
            selected = self.ns["diamond_pick"](x, pick=pick)
            self.assertEqual(selected.order, ("s", "b'", "c'", "d'"))
            np.testing.assert_array_equal(selected.lengths["b'"], np.array(b)[pick])
            expected = [x for i in pick for t in cells if t[0] == i for x in data[t]]
            np.testing.assert_array_equal(selected.values, expected)
            selected = self.ns["diamond_branch"](x, branch)
            expected = [x for t in cells if t[1] == branch[t[0]] for x in data[t]]
            np.testing.assert_array_equal(selected.values, expected)
            with self.assertRaisesRegex(ValueError, "pick"):
                self.ns["diamond_branch"](x, [1, 1, 2])

    def test_select_from_selected_rows(self):
        ns = compile_module("""
choose(x[b t], pick : [s]&b, which : &s)
    t : [b]int
    rows = x[b=pick]{q=t}
    rows[s=which]{p=q}
""")
        for which, expected in enumerate(([2], [0, 1], [])):
            layout = ns["pack_choose"](dict(b=3, t=[2, 0, 1], s=3), pick=[2, 0, 1], which=which)
            np.testing.assert_array_equal(ns["choose"](np.arange(3), _layout=layout), expected)

    def test_selected_extent_and_reduction(self):
        ns = compile_module("""
f(x[f b t], pick : [b]&b)
    t : [b]int
    y = x[b=pick]{q=t}
    sum{q} y + q + t
""")
        layout = ns["pack_f"](dict(b=3, t=[2, 0, 1]), pick=[2, 0, 1])
        x = np.arange(6).reshape(2, 3)
        np.testing.assert_array_equal(ns["f"](x, _layout=layout), [[5, 3, 1], [8, 9, 1]])

    def test_order_and_shapes(self):
        lengths = dict(a=1, b=[2], c=[2], d=[1, 0, 2, 1])
        right = self.ns["diamond_right"].specialize(DIAMOND)
        pack = right.pack
        for bad in ("abdc", "bacd", "abbc", "abc"):
            with self.assertRaises(ValueError):
                pack(lengths, bad)
        for bad in (dict(b=[1, 2]), dict(c=[-1]), dict(d=[1, 2]), dict(d=[1.5] * 4)):
            with self.assertRaises(ValueError):
                pack({**lengths, **bad})
        with self.assertRaisesRegex(ValueError, "packed length"):
            right(np.ones(3), _layout=pack(lengths))

    def test_scalar_call_in_dependent_scope(self):
        src = """i : [b]int
adjust(x : float, k : int, n : int) = x + n - k
step(x[b i]) = for i. adjust(x, i, |i|)
row(x[b i]) = for b. sum{i} adjust(x, i, |i|)
"""
        ns = compile_module(src)
        rows = ns["pack_rows"]([2, 0, 3])
        x = np.arange(5.)
        np.testing.assert_array_equal(ns["step"](x, _rows=rows), [2, 2, 5, 5, 5])
        np.testing.assert_array_equal(ns["row"](x, _rows=rows), [4, 0, 15])

    def test_row_gather_grid(self):
        ns = compile_module("""pick(x[a b c], q : [p a]int) → [p a c]
    b : [a]int
    x[b=q]
""")
        x = np.arange(10.).reshape(5, 2)
        q = np.array([[0, 2], [1, 0], [2**35, -1]])
        picked = ns["pick"](x, q, _rows=ns["pack_rows"]([2, 3]))
        np.testing.assert_array_equal(picked, x[[[0, 4], [1, 2], [1, 2]]])
        with self.assertRaisesRegex(ValueError, "empty row"):
            ns["pick"](x, q, _rows=ns["pack_rows"]([0, 5]))

    def test_exclusive_row_scan(self):
        ns = compile_module("""walk(x[p t], seed[p]) → [p]
    t : [p]int
    before, left = scan t exclusive with s = seed
        s * x + t + |t|
    sum{t} before + left
""")
        seed = np.array([5., 8., 1.])
        x = np.array([2., 3., 4.])
        # Row states are (5, 12, 39), (8), and (1, 5).
        result = ns["walk"](x, seed, _rows=ns["pack_rows"]([2, 0, 1]))
        np.testing.assert_array_equal(result, [56, 8, 6])
        empty = ns["walk"](x[:0], seed, _rows=ns["pack_rows"]([0, 0, 0]))
        np.testing.assert_array_equal(empty, seed)

    def test_feature_axes_lengths_and_coordinates(self):
        ns = compile_module(SOURCE + """
features(x[f a b c d]) = sum{(b d)} x
local(x[a b c d]) = for a b c d. x + d + |d| + b + c
""")
        lengths = dict(a=1, b=[2], c=[2], d=[1, 0, 2, 1])
        x = np.arange(12.).reshape(3, 4)
        features = ns["features"].specialize(DIAMOND)
        y = features(x, _layout=features.pack(lengths))
        np.testing.assert_array_equal(y, np.stack([x[:, :3].sum(1), x[:, 3]], axis=1))
        local = ns["local"].specialize(DIAMOND)
        y = local(x[0], _layout=local.pack(lengths))
        np.testing.assert_array_equal(y, [1, 4, 6, 6])

    def test_all_four_index_projections(self):
        # Build all DAGs up to a topological labeling. Each new index
        # can depend on any closed subset of its predecessors.
        graphs = [({}, [()])]
        for axis in "abcd":
            graphs = [
                ({**parents, axis: ps}, spaces + [s + (axis,) for s in spaces if set(ps) <= set(s)])
                for parents, spaces in graphs for ps in spaces
            ]
        self.assertEqual(len(graphs), 40)
        rng = np.random.default_rng(32)
        for parents, spaces in graphs:
            pairs = [(s, t) for s in spaces for t in spaces if t and set(t) < set(s)]
            for order in permutations(parents):
                if any(not set(parents[a]) <= set(order[:i]) for i, a in enumerate(order)):
                    continue
                # The oracle uses coordinate tuples as dictionary keys, never flat offsets.
                tables = {}

                def enumerate_space(axes):
                    points = [{}]
                    for a in order:
                        if a in axes:
                            points = [{**x, a: i} for x in points
                                      for i in range(tables[a][tuple(x[p] for p in parents[a])])]
                    return points

                for a in order:
                    ps = parents[a]
                    tables[a] = {tuple(x[p] for p in ps): rng.integers(0 if ps else 1, 4)
                                 for x in enumerate_space(ps)}
                lengths = {a: list(v.values()) if parents[a] else v[()] for a, v in tables.items()}
                layout = _pack_dag(lengths, order, parents=parents, spaces=spaces,
                                   projections=pairs, coordinates=[], reads=[])
                for src, dst in pairs:
                    rank = {tuple(x[a] for a in dst): i for i, x in enumerate(enumerate_space(dst))}
                    ref = [rank[tuple(x[a] for a in dst)] for x in enumerate_space(src)]
                    self.assertEqual(layout["projections"][src, dst].tolist(), ref, (parents, order, src, dst))

    def test_nested_generic_call(self):
        ns = compile_module(SOURCE + """
avg(x[i ...])
    assert i > 0
    (sum{i} x) / i
center(x[j ...]) = x - avg{j}(x)
center_cells(x[a b c d]) = center{d}(x)
""")
        center = ns["center_cells"].specialize(DIAMOND)
        layout = center.pack(dict(a=1, b=[2], c=[2], d=[2, 1, 1, 2]))
        actual = center(np.arange(6.), _layout=layout)
        np.testing.assert_array_equal(actual, [-.5, .5, 0, 0, -.5, .5])

    def test_two_roots(self):
        ns = compile_module("""i : [a]int
j : [b]int
cross(x[a i b j]) = sum{(a i)} x
""")
        lengths = dict(a=2, b=2, i=[1, 2], j=[2, 1])
        generic = compile_module("""collapse(x[a i b j]) = sum{i} x
finish(x[a b j]) = sum{j} x
""")
        x = PackedTensor(np.arange(9.), lengths, dict(i="a", j="b"), "baji")
        y = generic["collapse"](x)
        self.assertEqual(y.order, ("b", "a", "j"))
        np.testing.assert_array_equal(generic["finish"](y), [[1, 6], [14, 15]])
        # Interleaving the independent roots repeats i and j lengths.
        layout = ns["pack_cross"](lengths, "abij")
        out = ns["cross"](np.arange(9.), _layout=layout)
        np.testing.assert_array_equal(out, [0 + 3 + 5, 1 + 4 + 6, 2 + 7 + 8])
