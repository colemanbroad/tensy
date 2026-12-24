"""Tests for Tensy shape/dim inference and static checks."""

import glob
from pathlib import Path
import unittest

from tensy.infer import Shape, analyze


class TestInferAndCheck(unittest.TestCase):
    def test_reduction_reports_dependency_at_use_once(self):
        src = "bad(x[v e])\n    e : [v]int\n    sum{v} x\n"
        error, = analyze([("graph.tensy", src)]).diags
        self.assertEqual((error.line, error.col), (3, 4))
        self.assertIn("length of 'e' depends on 'v'", error.message)

    def test_extent_cycle_path(self):
        src = "a = b + 1\nb = c\nc = a\nf(x[a b c]) = x\n"
        result = analyze([("cycle.tensy", src)])
        self.assertTrue(any("a → b → c → a" in d.message for d in result.diags))

    def test_numeric_declarations(self):
        src = """type Batch int
type Time int
b : Batch
t : [b]Time
coord(x[b t]) = for t. t
width(x[b t]) = t
take(x[b t], pos : [b]&t) = x[t=pos]
"""
        result = analyze([("rows.tensy", src)])
        self.assertEqual(result.diags, [])
        self.assertEqual(result.domains, {"b": "Batch", "t": "Time"})
        self.assertEqual(result.funcs["coord"].return_shape, Shape(("b", "t"), "int"))
        self.assertEqual(result.funcs["width"].return_shape, Shape(("b",), "int"))

    def test_selected_coordinates(self):
        path = Path(__file__).resolve().parents[1] / "examples/dependent.tensy"
        result = analyze([(str(path), path.read_text())])
        self.assertEqual(result.diags, [])
        direct = result.funcs["selected_last_direct"]
        gather = direct.node.body[-1].expr
        self.assertEqual(result.expr_shapes[id(gather.tensor)], Shape(("b", "d"), "float"))
        self.assertEqual(direct.return_shape, Shape(("s", "d"), "float"))
        self.assertFalse(direct.index_bindings)
        fn = result.funcs["selected_last"]
        selected = fn.index_bindings["t'"]
        self.assertEqual(result.expr_shapes[id(selected)], Shape(("s",), "Time"))
        self.assertEqual(fn.extent_axes["t"], ("b",))
        self.assertEqual(fn.extent_axes["t'"], ("s",))
        self.assertEqual(fn.local_shapes["rows"], Shape(("s", "t'", "d"), "float"))
        self.assertEqual(fn.local_shapes["last"], Shape(("b",), "&t"))
        self.assertEqual(fn.local_shapes["ends"], Shape(("s",), "&t'"))
        self.assertEqual(fn.return_shape, Shape(("s", "d"), "float"))

    def test_nested_extent_substitution(self):
        src = """b : [a]int
c : [a b]int
select(x[a b c], pick : [s]&a)
    before = c
    y = x[a=pick]{j=b k=c}
    after = c
    k
coord(x[a b c]) = for c. c
"""
        result = analyze([("nested.tensy", src)])
        self.assertEqual(result.diags, [])
        fn = result.funcs["select"]
        self.assertEqual(fn.local_shapes["before"], Shape(("a", "b"), "int"))
        self.assertEqual(fn.local_shapes["after"], fn.local_shapes["before"])
        self.assertEqual(fn.extent_axes["j"], ("s",))
        self.assertEqual(fn.return_shape, Shape(("s", "j"), "int"))
        self.assertEqual(result.funcs["coord"].return_shape, Shape(("a", "b", "c"), "int"))
        self.assertNotIn("j", result.funcs["coord"].extent_axes)

    def test_opt_in_broadcasting_rejected_without_ellipsis(self):
        src = """strict_soft(x[i]) = exp(x) / sum{i} exp(x)
x : [a b]float
y = strict_soft{a}(x)
"""
        res = analyze([("t.tensy", src)])
        self.assertTrue(
            any("does not opt in to broadcasting with '...'" in d.message for d in res.diags),
            f"expected broadcast error, got: {res.diags}",
        )

    def test_opt_in_broadcasting_allowed_with_ellipsis(self):
        src = """softmax(x[i ...]) = exp(x) / sum{i} exp(x)
x : [a b]float
y = softmax{a}(x)
z = softmax{(a b)}(x)
"""
        res = analyze([("t.tensy", src)])
        self.assertEqual(res.diags, [])
        self.assertEqual(set(res.globals_["y"].axes), {"a", "b"})
        self.assertEqual(set(res.globals_["z"].axes), {"a", "b"})

    def test_multi_ellipsis_unify_and_outer_broadcast(self):
        src = """f(x[d ...], y[d ...]) = x + y
a : [b t d]float
c : [b k d]float
r = f(a, c)
"""
        res = analyze([("t.tensy", src)])
        self.assertEqual(res.diags, [])
        self.assertEqual(res.globals_["r"], Shape(("b", "t", "k", "d"), "float"))

    def test_output_axes_in_to_out_and_renaming(self):
        src = """gram(u[i k ...]) -> [i j ...] = u *k u{j=i}
concat(x[p ...], y[q ...]) -> [r ...]
    r = p + q
    for r. x[p=r] if r < p else y[q=r - p]
softmax(x[i ...]) = exp(x) / sum{i} exp(x)

u : [b tok dim]float
h : [b tok dim]float
rg : [reg dim]float
g = gram{tok dim -> tok tok'}(u)
c = concat{tok reg -> all}(h, rg)
s = softmax{tok -> tok2}(u)
"""
        res = analyze([("t.tensy", src)])
        self.assertEqual(res.diags, [])
        self.assertEqual(set(res.globals_["g"].axes), {"b", "tok", "tok'"})
        self.assertEqual(set(res.globals_["c"].axes), {"b", "dim", "all"})
        self.assertEqual(set(res.globals_["s"].axes), {"b", "dim", "tok2"})

    def test_dim_arity_and_contraction_errors(self):
        src = """softmax(x[i ...]) = exp(x) / sum{i} exp(x)
x : [a b]float
w : [c d]float
e1 = softmax{a b}(x)
e2 = x *a w
"""
        res = analyze([("t.tensy", src)])
        msgs = [d.message for d in res.diags]
        self.assertTrue(any("expects 1 index arg" in m for m in msgs), msgs)
        self.assertTrue(any("right operand" in m and "lacks index 'a'" in m for m in msgs), msgs)

    def test_ravel_unravel_and_tuple_gather(self):
        src = """x : [b ch vz vy vx]float
t = x{(gz pz)=vz (gy py)=vy (gx px)=vx}
tl : [tgt b gz gy gx proto]float
ti : [b gz gy gx](&gz, &gy, &gx)
tg = tl[(gz gy gx) = ti]
flat = tg{tok=ravel(gz gy gx)}
"""
        res = analyze([("t.tensy", src)])
        self.assertEqual(res.diags, [])
        self.assertEqual(res.globals_["t"].axes, ("b", "ch", "gz", "pz", "gy", "py", "gx", "px"))
        self.assertEqual(res.globals_["tg"].axes, ("tgt", "b", "gz", "gy", "gx", "proto"))
        self.assertEqual(res.globals_["flat"].axes, ("tgt", "b", "tok", "proto"))

    def test_first_class_dim_bound_aliases(self):
        src = """upconv_nb(x[o c ...], w[r c d]) -> [q d ...]
    q = o * 2
    for q. sum{c} x[o = q // 2] * w[r = q % 2]

upp = upconv_nb{-> p d}
tok = upconv_nb{n m r d -> p d}

x : [b o c]float
w : [r c d]float
z : [b n m]float
tw : [r m d]float
y1 = upp(x, w)
y2 = tok(z, tw)
"""
        res = analyze([("a.tensy", src)])
        self.assertEqual(res.diags, [])
        self.assertEqual(res.globals_["y1"], Shape(("b", "p", "d"), "float"))
        self.assertEqual(res.globals_["y2"], Shape(("b", "p", "d"), "float"))
        self.assertIn("upp", res.func_aliases)
        self.assertIn("tok", res.func_aliases)

    def test_named_dim_binds_aliases_ravel_and_log(self):
        src = """up(x[o c ...], w[r c d]) -> [q d ...]
    q = o * 2
    for q. sum{c} x[o = q // 2] * w[r = q % 2]

upd = up{c=e d=m}
x : [b p1 e]float
w : [r e m]float
y1 = upd{o=p1 -> p0}(x, w)
y2 = up{o=p1 c=e d=m -> p0}(x, w)
bad = upd{o=p1 nope=p1}(x, w)
z : [b h u]float
flat = z{hw=ravel(h u)}
log check_y = y1 if 1 == 1
"""
        res = analyze([("u.tensy", src)])
        errs = [d.message for d in res.diags if d.severity == "error"]
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("no index slot 'nope'", errs[0])
        self.assertEqual(res.globals_["y1"], Shape(("b", "p0", "m"), "float"))
        self.assertEqual(res.globals_["y2"], Shape(("b", "p0", "m"), "float"))
        self.assertEqual(res.globals_["flat"], Shape(("b", "hw"), "float"))

    def test_record_type_mismatch_caught(self):
        src = """type DConvW
    wa : [u c d]float

type UpW
    wt : [r c d]float

dconv(x[b p c], k : DConvW) -> [b p d]float = x *c k.wa
x : [b p c]float
u : UpW
y = dconv(x, u)
"""
        res = analyze([("a.tensy", src)])
        self.assertTrue(
            any("has type 'UpW', expected 'DConvW'" in d.message for d in res.diags),
            res.diags,
        )

    def test_literal_size_bounds_checked(self):
        src = """l = 12
z : [l b m]float
ok = z[l=3]
bad1 = z[l=12]
bad2 = z[l=-1]
"""
        res = analyze([("a.tensy", src)])
        errs = [d.message for d in res.diags if d.severity == "error"]
        self.assertEqual(len(errs), 2, errs)
        self.assertEqual(sum("always out of bounds" in m for m in errs), 2, errs)

    def test_unused_reduction_axis_warning(self):
        src = """x : [b c]float
bs : [d]float
y = sum{c} bs
"""
        res = analyze([("a.tensy", src)])
        warns = [d for d in res.diags if d.severity == "warning"]
        self.assertEqual(len(warns), 1, res.diags)
        self.assertIn("does not use index 'c'", warns[0].message)

    def test_all_examples_check_cleanly_with_expected_shapes(self):
        paths = sorted(glob.glob("examples/*.tensy"))
        self.assertGreaterEqual(len(paths), 6)
        files = [(p, Path(p).read_text(encoding="utf-8")) for p in paths]
        res = analyze(files)
        self.assertEqual(res.diags, [], f"unexpected diagnostics: {res.diags}")
        self.assertEqual(res.funcs["gpt2"].return_shape, Shape(("pos", "vo"), "float", has_ellipsis=True))
        self.assertEqual(res.funcs["gpttrain"].return_shape, Shape((), "GptW"))
        self.assertEqual(res.funcs["patchembed"].return_shape, Shape(("gz", "gy", "gx", "dim"), "float", has_ellipsis=True))
        self.assertEqual(res.funcs["residreg"].return_shape, Shape(("l", "grid", "dim"), "float", has_ellipsis=True))
        self.assertEqual(res.funcs["jem"].return_shape, Shape((), "float"))
        self.assertEqual(res.funcs["jem2"].return_shape, Shape((), "float"))
        self.assertEqual(res.funcs["jem_ema"].return_shape, Shape((), "TeachW"))
        self.assertEqual(res.funcs["unet"].return_shape, Shape(("b", "p", "k"), "float"))
        for name in ("x1", "x2", "x3", "x4", "x5", "y4", "y3", "y2", "y1"):
            self.assertEqual(res.funcs["unet"].local_shapes[name], Shape(("b",), "UnetLevel"))
        self.assertEqual(res.funcs["unetr"].return_shape, Shape(("b", "p", "k"), "float"))
        self.assertEqual(res.funcs["topk"].return_shape, Shape(("r",), "int", has_ellipsis=True))
        self.assertEqual(res.funcs["moe_gather"].return_shape, Shape(("m",), "float", has_ellipsis=True))
        self.assertEqual(res.funcs["moe_capacity"].return_shape, Shape(("n", "m"), "float", has_ellipsis=True))
        self.assertEqual(res.funcs["moe_aux_loss"].return_shape, Shape((), "float", has_ellipsis=True))
        self.assertEqual(res.funcs["mean"].return_shape.format(), "[...]float")
        structure = res.funcs["structure"].local_shapes
        self.assertEqual(structure["pick"], Shape(("b", "tok'"), "&tok"))
        self.assertEqual(set(structure["u"].axes), {"b", "tok'", "str", "sdim"})
        self.assertEqual(set(res.funcs["klterm"].local_shapes["tg"].axes), {"tgt", "b", "gz", "gy", "gx", "proto"})
        self.assertEqual(set(res.funcs["jem2"].local_shapes["s_logp"].axes), {"tgt", "b", "gz", "gy", "gx", "proto"})
        for name in ("ss", "tt"):
            self.assertEqual(set(structure[name].axes), {"b", "str", "tok'", 'tok"'})
        self.assertGreater(len(res.expr_shapes), 100)


if __name__ == "__main__":
    unittest.main()
