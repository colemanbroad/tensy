"""Selectors computed from the layout or from input data."""
from pathlib import Path
import unittest

import numpy as np

from tensy import jaxshim
from tensy.infer import analyze
from tensy.tojax import JaxCompiler


def compile_module(source):
    analysis = analyze([("test.tensy", source)])
    if analysis.diags:
        raise AssertionError(analysis.diags)
    ns = {}
    with jaxshim.installed():
        exec(JaxCompiler(analysis).compile(), ns)
    return ns


class TestPyramid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = Path(__file__).resolve().parents[1] / "examples/pyramid.tensy"
        cls.ns = compile_module(src.read_text())

    def test_layout_only(self):
        lengths = dict(l=3, p=[4, 2, 1], c=[1, 2, 3])
        levels = [np.arange(p*c).reshape(p, c) + i*10
                  for i, (p, c) in enumerate(zip(lengths["p"], lengths["c"]))]
        for order in ("lpc", "lcp"):
            x = np.concatenate([(a if order == "lpc" else a.T).ravel() for a in levels])
            layout = self.ns["pack_decoder_skips"](lengths, order)
            np.testing.assert_array_equal(layout["lengths"]["p'"], [1, 2, 4])
            np.testing.assert_array_equal(layout["lengths"]["c'"], [3, 2, 1])
            expected = np.concatenate([a.ravel() for a in reversed(levels)])
            for scale in (1, -2):
                y = self.ns["decoder_skips"](scale*x, _layout=layout)
                np.testing.assert_array_equal(y, scale*expected)
            last = self.ns["pack_bottleneck"](lengths, order)
            np.testing.assert_array_equal(self.ns["bottleneck"](x, _layout=last), levels[-1].ravel())

    def test_scalar_slices(self):
        ns = compile_module("""total(x[a]) = sum{a} x
diff(x[b t])
    t : [b]int
    first = x[b=0]
    total(first) - total(x[b=1])
first_row(x[b t]) -> [t']
    t : [b]int
    x[b=0]
""")
        for n in (0, 3):
            lengths = dict(b=2, t=[n, 1])
            x = np.arange(1., n+2)
            layout = ns["pack_diff"](lengths)
            self.assertEqual(ns["diff"](x, _layout=layout), x[:n].sum() - x[-1])
            layout = ns["pack_first_row"](lengths)
            self.assertEqual(layout["lengths"], {"t'": n})
            np.testing.assert_array_equal(ns["first_row"](x, _layout=layout), x[:n])

    def test_index_values(self):
        ns = compile_module("""b : int
t : [b]int
first(x[b t])
    q = t[b=0]
    sum{q} x[b=0]
coords(x[b t])
    q = t[b=0]
    for q. q
first_pick(x[b t], i : [b]&t)
    q = t[b=0]
    y = x[b=0]
    y[q=i[b=0]]
widths(x[b t], pick : [s]&b)
    q = t[b=pick]
    q
from_lengths(n : [b]int, pick : [s]&b)
    t = n
    q = t[b=pick]
    q
""")
        x = np.array([2., 4., 5.])
        sizes = dict(b=3, t=[2, 0, 1])
        layout = ns["pack_first"](sizes)
        self.assertEqual(len(layout["selectors"]), 1)
        self.assertEqual(ns["first"](x, _layout=layout), 6)
        np.testing.assert_array_equal(ns["coords"](x, _layout=ns["pack_coords"](sizes)), [0, 1])
        pick = np.array([2, 1, 0, 2])
        layout = ns["pack_widths"](dict(s=4, **sizes), pick=pick)
        np.testing.assert_array_equal(ns["widths"](x, _layout=layout), [1, 0, 2, 1])
        np.testing.assert_array_equal(ns["from_lengths"](np.array(sizes["t"]), pick), [1, 0, 2, 1])
        layout = ns["pack_first_pick"](dict(b=2, t=[2, 1]))
        self.assertEqual(ns["first_pick"](x, np.array([1, 0]), _layout=layout), 4)

    def test_empty_levels(self):
        lengths = dict(l=0, p=[], c=[])
        layout = self.ns["pack_decoder_skips"](lengths)
        self.assertEqual(self.ns["decoder_skips"](np.empty(0), _layout=layout).size, 0)
        with self.assertRaisesRegex(ValueError, "coordinates"):
            self.ns["pack_bottleneck"](lengths)

    def test_data_dependent_sizes(self):
        lengths = dict(l=3, p=[2, 0, 1], c=[1, 1, 1])
        run = self.ns["run_route_levels"]
        for sign, ids in [(1, [0, 1, 0, 1, 2]), (-1, [0, 1] * 3)]:
            x = np.array([1., 2., sign])
            y, sizes = run(x, _lengths=lengths)
            np.testing.assert_array_equal(y, x[ids])
            np.testing.assert_array_equal(sizes["p'"], [2, 2, len(ids)-4])

    def test_shared_computed_selector(self):
        ns = compile_module("""
last(x[b t], end : [b]&t, flag[b])
    t : [b]int
    pick[b] = b if flag > 0 else 0
    rows = x[b=pick]{q=t}
    pos = end[b=pick]{q=t}
    rows[q=pos]
""")
        lengths = dict(b=3, t=[2, 1, 3])
        layout = ns["pack_last"](lengths, flag=np.array([0., 0., 1.]))
        self.assertEqual(len(layout["selectors"]), 1)
        y = ns["last"](np.arange(6), np.array([1, 0, 2]), _layout=layout)
        np.testing.assert_array_equal(y, [1, 1, 5])

    def test_extent_based_selector(self):
        ns = compile_module("""
first_empty_fallback(x[b t])
    t : [b]int
    pick[b] = b if t > 0 else 0
    rows = x[b=pick]{q=t}
    q
""")
        layout = ns["pack_first_empty_fallback"](dict(b=3, t=[2, 0, 1]))
        result = ns["first_empty_fallback"](np.arange(3), _layout=layout)
        np.testing.assert_array_equal(result, [2, 2, 1])

    def test_rebinding_and_bounds(self):
        ns = compile_module("""
choose(x[b t], shift : int)
    t : [b]int
    pick = b - 1
    pick = pick - shift
    x[b=pick]{q=t}
""")
        lengths = dict(b=2, t=[1, 2])
        y, _ = ns["run_choose"](np.arange(3), 1, _lengths=lengths)
        np.testing.assert_array_equal(y, [0])
        with self.assertRaisesRegex(ValueError, "coordinates"):
            ns["pack_choose"](lengths, shift=2)
