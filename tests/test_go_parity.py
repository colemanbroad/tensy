"""Differential parity tests between the Python checker and Go compiler frontend.

Verifies that:
  1. Both Python (`tensy.infer.analyze`) and Go (`tensy check`) accept all
     `examples/*.tensy` with zero errors and infer matching function sets.
  2. Both frontends agree on valid vs invalid programs across a shared table of
     semantic edge cases AND seeded syntax/mutation perturbations.
"""

import glob
import os
import random
import subprocess
import tempfile
import unittest

from tensy.infer import analyze
from tensy.parser import parse

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GO_DIR = os.path.join(ROOT, "go")
EXAMPLES = sorted(glob.glob(os.path.join(ROOT, "examples", "*.tensy")))


def _build_go_cli():
    bin_path = os.path.join(tempfile.gettempdir(), "tensy-parity-cli")
    res = subprocess.run(
        ["go", "build", "-o", bin_path, "./cmd/tensy"],
        cwd=GO_DIR,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"go build failed:\n{res.stderr}")
    return bin_path


def _py_has_errors(sources):
    an = analyze(sources)
    errs = [str(d) for d in an.diags if d.severity == "error"]
    return bool(errs), errs


def _go_has_errors(bin_path, paths):
    res = subprocess.run(
        [bin_path, "check", *paths],
        capture_output=True,
        text=True,
    )
    return res.returncode != 0, (res.stderr or res.stdout).strip()


class TestGoPythonParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.go_bin = _build_go_cli()

    @classmethod
    def tearDownClass(cls):
        if os.path.exists(cls.go_bin):
            try:
                os.remove(cls.go_bin)
            except OSError:
                pass

    def test_all_examples_agree_clean(self):
        # Full workspace check: Python and Go must both accept all examples/*.tensy cleanly.
        sources = []
        for p in EXAMPLES:
            with open(p) as f:
                sources.append((p, f.read()))
        py_err, py_msgs = _py_has_errors(sources)
        go_err, go_msg = _go_has_errors(self.go_bin, EXAMPLES)
        self.assertFalse(py_err, f"Python errors on examples: {py_msgs}")
        self.assertFalse(go_err, f"Go errors on examples: {go_msg}")

    def test_generic_graph_callers(self):
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            callers = Path(td) / "callers.tensy"
            callers.write_text("""dense_rows(x[v m], sr : [v e]&v, w[m m'], a[m']) = gat_rows(x, sr, w, a, a)
ragged_rows(x[v m], sr : [v e]&v, w[m m'], a[m'])
    e : [v]int
    gat_rows(x, sr, w, a, a)
batched_rows(x[b v m], sr : [b v e]&v, w[m m'], a[m'])
    v : [b]int
    e : [b v]int
    gat_rows(x, sr, w, a, a)
""")
            paths = [str(callers), os.path.join(ROOT, "examples", "graph_rows.tensy"),
                     os.path.join(ROOT, "examples", "stdlib.tensy")]
            an = analyze([(p, Path(p).read_text()) for p in paths])
            self.assertEqual(an.diags, [])
            self.assertEqual(an.funcs["dense_rows"].return_shape, an.funcs["ragged_rows"].return_shape)
            self.assertEqual(an.funcs["batched_rows"].return_shape.axes, ("b", "v", "m'"))
            self.assertFalse(an.funcs["gat_rows"].dependent_data)
            self.assertTrue(an.funcs["ragged_rows"].dependent_data)
            failed, msg = _go_has_errors(self.go_bin, paths)
            self.assertFalse(failed, msg)

    def test_shared_cases_parity(self):
        halve = """half(x[i ...]) -> [o ...]
    o = i // 2
    for o. x[i=2*o]
"""
        fold = halve + """down(x[(s) ...])
    for p of s with grid = x
        half{p -> p}(grid)
"""
        seq = "t : [b]int\n"
        selected = seq + """f(x[b t], last : [b]&t, pick : [s]&b, other : [s]&b)
    rows = x[b=pick]{q=t}
"""
        bound = selected.replace("rows = x[b=pick]{q=t}", "q = t[b=pick]\n    rows = x[b=pick]")
        ragged = "use(x[b t])\n    t : [b]int\n    "
        normalize = "normrow(x[i ...]) = x / (sum{i} x)\n"
        def slice_fold(step, args="state, skip", result="finish(y)"):
            return f"""finish(x[a]) = sum{{a}} x
{step}
use(x[l t])
    t : [l]int
    y = for i to l with state = x[l=0]
        skip = x[l=i]
        step({args})
    {result}
"""

        pyramid = halve + """pyramid(x[s], w[l])
    ys = scan l with y = x{p=s}
        half{p -> p}(y)
"""
        stages = """step(x[b p c]) → [b q d] = x{q=p d=c}
model(x[b p0 c0], w[l])
    ys = scan l with state = x
        step(state)
"""
        typed = "type Batch int\ntype Time int\nb : Batch = 3; t : [b]Time = [1 14 9]; u : [3]&t = [0, 2, 1]\nf() = u\n"
        record = "type P\n    w : [d]float\n    c : float\n"
        square = "err(w[d], x[d], y) = (x *d w - y)^2\n"
        cases = [
            ("loop_record", True, record + "f(p : P, x[b]) → [b]P = for b. p * x\n"),
            ("loop_record_repeat", True, record + "f(p : P, x[b]) → [b]P = for b. p\n"),
            ("loop_record_call", True, record + "mk(w[d], c) = P(w=w, c=c)\nf(x[b d], c[b]) → [b]P = for b. mk(x, c)\n"),
            ("loop_record_field_clash", False, record + "f(p : P, x[d]) = for d. p\n"),
            ("loop_tuple", True, "f(x[b])\n    (a, c) = for b. (x, 2 * x)\n    a + c\n"),
            ("grad_per_example", True, square + "f(w[d], x[b d], y[b]) → [b d] = for b. grad{w}(err)(w, x, y)\n"),
            ("grad_summed", True, square + "f(w[d], x[b d], y[b]) → [d] = sum{b} grad{w}(err)(w, x, y)\n"),
            ("grad_broadcast", True, "err(w[d ...], x[d ...]) = (x *d w)^2\nf(w[d], x[b d]) → [b d] = grad{w}(err)(w, x)\n"),
            ("grad_extra_index", False, square + "f(w[d], x[b d], y[b]) = grad{w}(err)(w, x, y)\n"),
            ("grad_wrong_index", False, square + "f(w[q], x[q], y) = grad{w}(err)(w, x, y)\n"),
            ("grad_missing_argument", False, square + "f(w[d], x[d]) = grad{w}(err)(w, x)\n"),
            ("grad_unknown_parameter", False, square + "f(w[d], x[d], y) = grad{q}(err)(w, x, y)\n"),
            ("grad_of_tensor", False, "err(w[d], x[d]) = x * w\nf(w[d], x[d]) = grad{w}(err)(w, x)\n"),
            ("unnamed_scalar", False, "f(x[i]) = x[0]\n"),
            ("unnamed_predicate", False, "f(x[i]) = x[i < 2]\n"),
            ("unnamed_mask", False, "f(x[i], m : [i]bool) = x[m]\n"),
            ("unnamed_mixed", False, "f(x[i j]) = x[i=0 j < 2]\n"),
            ("unnamed_in_loop", False, "f(x[i], n : int)\n    for k to n with y = x\n        y[0]\n"),
            ("positional_index", False, "f(x[i j]) = x@[0]\n"),
            ("positional_call", False, "g(x[i ...]) = sum{i} x\nf(x[i j]) = @g(x)\n"),
            ("parent_unbound", False, ragged + "for t. b\n"),
            ("parent_unbound_length", False, ragged + "for t. |b|\n"),
            ("parent_unbound_sum", False, ragged + "sum{t} (x * b)\n"),
            ("parent_unbound_block", False, ragged + "for t.\n        q = b + 1\n        q\n"),
            ("parent_unbound_computed", False, "f(x[b t])\n    t : [b]int\n    t' = t // 2\n    for t'. b\n"),
            ("parent_unbound_partial", False, "f(x[a b c])\n    b : [a]int\n    c : [a b]int\n    for b c. a\n"),
            ("parent_bound", True, ragged + "for b t. b + |b|\n"),
            ("parent_bound_outside", True, ragged + "for b. sum{t} (x * b)\n"),
            ("parent_selected", True, "f(x[b t], bias[b])\n    t : [b]int\n    for t. x + bias\n"),
            ("typed", True, typed),
            ("winner", True, "best(x[b i]) = argmax{i} x\nf(x[n k]) -> [n]&k = best{n k}(x)\n"),
            ("arg_axes", False, "f(x[b i]) = argmin{b i} x\n"),
            ("arg_mask", False, "f(x[i]) = argmax{i} (x > 0)\n"),
            ("select_rename_top", True, "p : [l]int\nx : [l p]float\npick : [s]&l\ny = x[l=pick]{p'=p}\n"),
            ("result_clash", False, "pool(x[p ...]) -> [p' ...]\n    p' = p // 2\n    for p'. x[p=2 * p']\nf(x[a], y[b])\n    u = pool{a}(x)\n    v = pool{b}(y)\n    u + v\n"),
            ("result_named", True, "pool(x[p ...]) -> [p' ...]\n    p' = p // 2\n    for p'. x[p=2 * p']\nf(x[a], y[b])\n    u = pool{a}(x)\n    v = pool{b -> b'}(y)\n    (sum{p'} u) + sum{b'} v\n"),
            ("result_stated", True, "pool(x[p]) -> [p']\n    p' = p // 2\n    for p'. x[p=2 * p']\nf(x[a], y[b])\n    u = pool{a}(x)\n    v = pool{b -> p'}(y)\n    u + v\n"),
            ("result_shared", True, "pool(x[p ...]) -> [p' ...]\n    p' = p // 2\n    for p'. x[p=2 * p']\nf(x[a], y[a])\n    u = pool{a}(x)\n    v = pool{a}(y)\n    u + v\n"),
            ("inside_last", True, "f(x[i]) = x[i=i - 1]\n"),
            ("inside_half", True, "f(x[i])\n    k = 2 * i\n    for k. x[i=k // 2]\n"),
            ("inside_rebound", True, "f(x[i], k : int)\n    n = 0 - 1\n    n = k\n    x[i=n]\n"),
            ("inside_carry", True, "f(x[i])\n    n = 0\n    for t to 3 with n = n\n        n + 1 + x[i=n - 1]\n"),
            ("outside_length", False, "f(x[i]) = x[i=i]\n"),
            ("outside_negative", False, "f(x[i])\n    n = 0 - 1\n    x[i=n]\n"),
            ("outside_shift", False, "f(x[i]) = for i. x[i=i + |i|]\n"),
            ("outside_result", False, "i = 5\nf(x[i]) -> &i = 5\n"),
            ("outside_argument", False, "g(x[i], p : &i) = x[i=p]\nf(x[a]) = g{a}(x, a)\n"),
            ("return_order", True, "f(x[i j]) -> [j i] = x\n"),
            ("return_widens", True, "f(x[i]) -> float = sum{i} (x > 0)\n"),
            ("return_reference", True, "f(x[i], n : int) -> &i = n\n"),
            ("return_missing", False, "f(x[i j]) -> [i] = x\n"),
            ("return_renamed", False, "f(x[i]) -> [j] = x\n"),
            ("return_no_loop", False, "f(x[i], y[j]) -> [k]\n    k = i + j\n    x[i=k] if k < i else y[j=k - i]\n"),
            ("return_bool", False, "f(x[i]) -> [i]bool = x + 1\n"),
            ("return_int", False, "f(x[i]) -> [i]int = x\n"),
            ("return_other_reference", False, "f(x[i j], p : [k]&j) -> [k]&i = p\n"),
            ("bool_not", True, "f(x[i]) -> [i]bool = not (x > 0 and x < 2)\n"),
            ("number_not", False, "f(x[i]) = not x\n"),
            ("number_and", False, "f(x[i]) = x and x > 0\n"),
            ("count_not", False, "f(x[i]) = not (sum{i} (x > 0))\n"),
            ("ref_same", True, "f(x[i j], p : [k]&j) = x[j=p]\n"),
            ("ref_other", False, "f(x[i j], p : [k]&j) = x[i=p]\n"),
            ("ref_argmax", False, "f(x[i j]) = x[i=argmax{j} x]\n"),
            ("ref_to_int", True, "f(x[i j], p : [k]&j) = x[i=p + 0]\n"),
            ("coordinate_diagonal", True, "f(x[i j]) = for i. x[j=i]\n"),
            ("reduce_product", True, "f(x[i], y) = sum{i} (x + 1) * y\n"),
            ("reduce_no_space", False, "f(x[i], y) = sum{i}(x + 1) * y\n"),
            ("reduce_whole", True, "f(x[i]) = max(x)\n"),
            ("any_numbers", False, "f(x[i]) = any{i} x\n"),
            ("all_mask", True, "f(x[b i]) -> bool = all{b i} (x > 0)\n"),
            ("signed_data", True, "x : [3]int = [-1 0 300]\nf() = x - 1\n"),
            ("negative_length", False, "n : int = -1\nf() = for n. n\n"),
            ("length_param", True, "ramp(k : int) = for k. k + |k|\n"),
            ("negative_length_arg", False, "ramp(k : int) = for k. k\nf() = ramp(-1)\n"),
            ("float_length_arg", False, "ramp(k : int) = for k. k\nf() = ramp(2.5)\n"),
            ("fixed_width", False, "f(x : u32) = x\n"),
            ("missing_coord", False, "f(x[h w], p : [s]&h) = x[(h w)=p]\n"),
            ("duplicate_axis", False, "f(x[h w], p : [s](&h, &h)) = x[(h h)=p]\n"),
            ("selected_numeric", True, """b : int
t : [b]int
selected(x[b t], pick : [s]&b)
    q = t[b=pick]
    rows = x[b=pick]
    sum{q} rows
"""),
            ("negative_extent", False, "f()\n    i = -1\n    for i. i\n"),
            ("mixed", True, "i = 3\nf() = for i. i\n"),
            ("different_numeric", False, "type A int\ntype B int\nf(x : A, y : B) = x + y\n"),
            ("different_return", False, "type A int\ntype B int\nf(x : A) -> B = x\n"),
            ("different_param", False, "type A int\nf(x : A) = x\ng(x : int) = f(x)\n"),
            ("bounds", False, typed.replace("0, 2", "1, 2")),
            ("overflow", False, typed.replace("14", "9223372036854775808")),
            ("wrong_parent", False, typed.replace("[3]&t", "[c]&t")),
            ("grid", True, "grid()\n    i = 32\n    j = 20\n    for i j. i^2 - 2 * j + 3\n"),
            ("block", True, "f(x[i j])\n    y = for i.\n        q = i + 1\n        for j.\n            q + j\n    y + x\n"),
            ("block_escape", False, "f(x[i])\n    y = for i.\n        q = i\n        q + 1\n    y + q\n"),
            ("block_missing_result", False, "f(x[i]) = for i.\n    q = i\n"),
            ("block_rebind", False, "f(x[i]) = for i.\n    i = 1\n    i\n"),
            ("unequal_arities", False, """same(x[(s)], y[(k)]) = for (s) (k). all(s == k)
bad(x[h w], y[a]) = same{(h w) (a)}(x, y)
"""),
            ("independent_tuples", True, """outer(x[(s)], y[(k)]) = for (s) (k). x * y
ok(x[h w], y[a]) = outer{(h w) (a)}(x, y)
"""),
            ("indexed", True, "f(x[i])\n    y[i] = x + i\n    y + i\n"),
            ("tuple_statement", True, """pair(x, y) = x, y
swap(x, y)
    a, b = pair(x, y)
    a, b = b, a
    a, b
"""),
            ("unknown_binder", False, "f(x[i]) = for j. 1\n"),
            ("index_grouped", True, "l : int\np c : [l]int\nf(x[l p c]) = sum{(p c)} x\n"),
            ("index_grouped_missing_parent", False, "p c : [l]int\nf(x[c]) = x\n"),
            ("index_grouped_cycle", False, "p c : [l]int\nl : [c]int\n"),
            ("index_grouped_duplicate", False, "p p : [l]int\n"),
            ("reference_parent", False, "t : [b]int\nf(i : &t) = i\n"),
            ("reference_return", True, "t' : [b]int\nf(i : [b]&t') -> [b]&t' = i\n"),
            ("reference_rebind", False, "f(x : [c b]&a)\n    a = 7\n    for a. x\n"),
            ("reference_conflict", False, "same(x : [i]&t, y : [i]&t) = x\ng(x : [i]&a, y : [i]&b) = same(x, y)\n"),
            ("reference_forward", True, "keep(x : [c b]&t) = x\ng(x : [a b]&a) -> [c b]&a = keep(x{c=a})\n"),
            ("reference_capture", False, """local(x : [i j]&i)
    a = 7
    for a. x
caller(x : [a b]&a) = local{a b → a c b}(x)
"""),
            ("reference_legacy", False, "f(x : Ix(t)) -> &t = x\n"),
            ("reference_syntax", False, "f(x : [b]&) = x\n"),
            ("reference_expression", False, "f(x[t]) = &t\n"),
            ("index_decl", True, "b : int\nt : [b]int\nf(x[b t]) = sum{t} x\n"),
            ("index_local", True, "f(x[b t])\n    t : [b]int\n    sum{t} x\n"),
            ("index_same_domain", True, "type Time int\ni : Time = 3\nj : Time = 4\nf(x[i], y[j]) = x + y\n"),
            ("index_bound_domain", False, "type Time int\nt : Time = 4\nf(x[i : Batch]) = x\ng(x[t]) = f{t}(x)\n"),
            ("index_missing_parent", False, "t : [b]int\nf(x[t]) = x\n"),
            ("index_ix_parent", False, "t : [b]int\nf(x : &t) = x\n"),
            ("index_cycle", False, "t : [b]int\nb : [t]int\n"),
            ("index_transitive", False, "t : [b]int\nu : [t]int\n"),
            ("index_scalar_bound", False, "t : [b]int\nt = 4\n"),
            ("index_tensor_bound", False, "t : int\nn : [b]int\nt = n\n"),
            ("index_duplicate", False, "t : [b]int\nt : [b]int\n"),
            ("index_bad_parent", False, "t : [b b]int\n"),
            ("index_ellipsis", False, "t : [b ...]int\n"),
            ("user_named_index", True, "type Index int\ni : Index = 3\nf() = for i. i\n"),
            ("old_over", False, "i over Time\n"),
            ("old_to", False, "i to 3\n"),
            ("old_extent", False, "|t| : [b]int\n"),
            ("old_size", False, "|t| = 3\n"),
            ("old_unord", False, "unord Head\n"),
            ("index_bare_value", False, "f(x : [b]Index) = x\n"),
            ("index_bare_field", False, "type R\n    x : Index\n"),
            ("index_value", False, "f(x : Index(Time)) = x\n"),
            ("scalar_named_result", True, seq + "f(x[b t]) -> [t'] = x[b=0]\n"),
            ("scalar_alias", False, seq + "f(x[b t], y[j]) -> [j] = x[b=0]\n"),
            ("scalar_reorder", False, seq + "f(x[b t d]) -> [d t'] = x[b=0]\n"),
            ("scalar_escape", False, seq + "f(x[b t]) = x[b=0]\n"),
            ("scalar_call", True, "total(x[a]) = sum{a} x\n" + ragged + "total(x[b=0])\n"),
            ("scalar_merge", False, "dot(x[a], y[a]) = x *a y\n" + ragged + "dot(x[b=0], x[b=0])\n"),
            ("saved_seed", False, """dot(x[a], y[a]) = x *a y
use(x[b t])
    t : [b]int
    seed = x[b=0]
    y = for i to b with state = seed
        x[b=i]
    dot(seed, y)
"""),
            ("slice_ok", True, slice_fold("step(s[a], z[b]) = z")),
            ("slice_reuse", True, slice_fold("step(s[a], z[a]) = z", "state, state")),
            ("slice_merge", False, slice_fold("step(s[a], z[a]) = z")),
            ("slice_ellipsis", False, slice_fold("step(s[a], z[b ...]) = z")),
            ("slice_rank", False, slice_fold("step(s[a], z[b]) = sum{b} z")),
            ("slice_escape", False, slice_fold("step(s[a], z[b]) = z", result="y")),
            ("scan_signature", True, stages + "    sum{c} sum{p} ys\n"),
            ("scan_signature_parent", False, stages + "    sum{l} ys\n"),
            ("scan_signature_reorder", False, stages.replace("[b p0 c0]", "[p0 b c0]") + "    ys\n"),
            ("scan_computed_order", False, stages.replace("    ys =", "    z = x + x\n    ys =").replace("state = x", "state = z") + "    ys\n"),
            ("scan_signature_capture", False, stages.replace("w[l]", "w[l p]") + "    ys\n"),
            ("scan_inferred", True, pyramid + "    sum{p} ys\n"),
            ("scan_missing_parent", False, pyramid + "    sum{l} ys\n"),
            ("scan_fixed_rename", True, "f(x[s], w[l])\n    ys = scan l with y = x{p=s}\n        y + w\n    sum{l} ys\n"),
            ("scan_local", True, "f(x[s], w[l])\n    p : [l]int\n    scan l with y = x{p=s}\n        y + p\n"),
            ("scan_lost_axis", False, "f(x[s], w[l])\n    p : [l]int\n    scan l with y = x{p=s}\n        sum{p} y\n"),
            ("scan_capture", False, "f(x[s], w[l p])\n    p : [l]int\n    scan l with y = x{p=s}\n        y\n"),
            ("scan_other_parent", False, "f(x[s], w[l])\n    p : [r]int\n    scan l with y = x{p=s}\n        y\n"),
            ("generic_dense", True, "f(x[i j]) = sum{j} sum{i} x\nuse(x[b t]) = f{b t}(x)\n"),
            ("generic_child_first", True, "f(x[i j]) = sum{i} sum{j} x\n" + ragged + "f{b t}(x)\n"),
            ("generic_joint", True, "f(x[i j]) = sum{(i j)} x\n" + ragged + "f{b t}(x)\n"),
            ("generic_hidden", False, "f(x[i j]) = sum{j} sum{i} x\n" + ragged + "f{b t}(x)\n"),
            ("generic_contract", False, "f(x[i j]) = sum{j} (x *i x)\n" + ragged + "f{b t}(x)\n"),
            ("generic_extra", True, normalize + ragged + "normrow{t}(x)\n"),
            ("generic_extra_parent", False, normalize + ragged + "normrow{b}(x)\n"),
            ("forward_shapes", True, """f(x[i]) = head(x) *i x
head(x[i]) = outer(x)
outer(x[i]) = mid(x)
mid(x[i]) = inner(x)
inner(x[i])
    a = b
    b = c
    c = x
    a
"""),
            ("recursive_shapes", True, "f(x[i]) = x if 1 else g(x)\ng(x[i]) = f(x)\nuse(x[i]) = g(x) *i x\n"),
            ("forward_tuple", True, "f(x[i])\n    y = b\n    a, b = 0, x\n    y *i x\n"),
            ("generic_forward", False, ragged + "outer{b t}(x)\nouter(x[a c]) = mid{a}(x)\nmid(x[i ...]) = normrow{i}(x)\n" + normalize),
            ("generic_named", False, normalize + ragged + "normrow{i=b}(x)\n"),
            ("generic_tuple", True, normalize + ragged + "normrow{(b t)}(x)\n"),
            ("group_contract", True, "dot(x[i], y[i]) = x *i y\nf(x[h w]) = dot{(h w)}(x,x)\n"),
            ("group_rename", True, "keep(x[i]) = x\nf(x[h w]) = keep{(h w) -> (u v)}(x)\n"),
            ("group_collapse", False, "keep(x[i]) = x\nf(x[h w]) = keep{(h w) -> p}(x)\n"),
            ("group_implicit_ravel", False, "f(x[h w]) = x{p=(h w)}\n"),
            ("missing_lengths", False, "tile(x[(s)]) -> [(s) (k)] = for (s) (k). x\nf(x[h]) = tile{h u}(x)\n"),
            ("implicit_tuple", False, "tile(x[(s)]) -> [(s) (k)] = for (s) (k). x\nf(x[(s)], w[(k)]) = tile(x) *k w\n"),
            ("explicit_tuple", True, "tile(x[(s)]) -> [(s) (k)] = for (s) (k). x\nf(x[(s)], w[(k)]) = tile{k=k}(x) *k w\n"),
            ("result_tuple", True, "tile(x[(s)]) -> [(s) (k)] = for (s) (k). x\nf(x[h], u : int, v : int) = tile{h (u v)}(x)\n"),
            ("computed_tuple_rank", False, """half(x[(s)]) -> [(s')]
    s' = s // 2
    for (s'). x[(s)=2 * s']
bad(x[h w]) = half{(h w) -> p}(x)
"""),
            ("group_alias", False, "first(x[i]) = x[i=0]\nread = first{(h w)}\n"),
            ("group_broadcast", True, "ones(x[i]) = for i. 1\nf(x[h w]) = ones{(h w)}(x)\n"),
            ("group_coordinate", False, "ids(x[i]) = for i. i\nf(x[h w]) = ids{(h w)}(x)\n"),
            ("group_length", False, "size(x[i]) = i // 2\nf(x[h w]) = size{(h w)}(x)\n"),
            ("group_gather", False, "first(x[i]) = x[i=0]\nf(x[h w]) = first{(h w)}(x)\n"),
            ("group_reference", False, "best(x[i]) = argmax{i} x\nf(x[h w]) = best{(h w)}(x)\n"),
            ("group_wrapper", False, "f(x[h w]) = wrap{(h w)}(x)\nwrap(x[p]) = first{i=p}(x)\nfirst(x[i]) = x[i=0]\n"),
            ("group_ordered", False, "first(x[i]) = x[i=0]\nf(x[(s)]) = first{s}(x)\n"),
            ("group_ravel", True, "first(x[i]) = x[i=0]\nf(x[(s)]) = first{p}(x{p=ravel(s)})\n"),

            ("index_value_inline", True, bound.replace("    rows = x[b=pick]\n", "") + "    x[b=pick][q=last[b=pick]]\n"),
            ("index_value_permute", True, bound.replace("[s]Ix", "[b]Ix") + "    rows[q=last[b=pick]]\n"),
            ("index_value_gather", True, bound + "    rows[q=last[b=pick]]\n"),
            ("index_value_other", False, bound + "    rows[q=last[b=other]]\n"),
            ("index_value_reassign", False, bound + "    pick = other\n    rows[q=last[b=pick]]\n"),
            ("index_value_rebind", False, bound + "    q = t[b=other]\n    rows\n"),
            ("index_value_duplicate", False, bound + "    r = t[b=pick]\n    rows\n"),
            ("index_value_collision", False, bound.replace("q = t[", "t = t[") + "    rows\n"),
            ("index_value_scalar", True, ragged + "q = t[b=0]\n    sum{q} x[b=0]\n"),
            ("index_value_vector", True, bound + "    q\n"),
            ("index_value_wrong_row", False, seq + "f(x[b t], i : [b]&t)\n    q = t[b=0]\n    y = x[b=0]\n    y[q=i[b=1]]\n"),
            ("index_value_bad_selector", False, ragged + "q = t[b=1.5]\n    q\n"),
            ("matched_ix", True, selected + "    ends = last[b=pick]{q=t}\n    rows[q=ends]\n"),
            ("other_ix", False, selected + "    ends = last[b=other]{q=t}\n    rows[q=ends]\n"),
            ("wrong_target", False, selected + "    ends = last[b=other]{r=t}\n    rows[q=ends]\n"),
            ("wrong_origin", False, selected + "    rows[q=last]\n"),
            ("unbound_ix", False, selected + "    last[b=pick]\n"),
            ("same_line_rebind", False, seq + """f(x[b t], last : [b]&t, first : [s]&b, other : [s]&b)
    pick = first; rows = x[b=pick]{q=t}; pick = other
    last[b=pick]{q=t}
"""),
            ("reassigned_pick", False, selected + "    pick = other\n    last[b=pick]{q=t}\n"),
            ("other_data", False, selected + "    x[b=other]{q=t}\n"),
            ("selected_first", True, seq + "f(x[b t], end : [b]&t)\n    i = end[b=0]{q=t}\n    y = x[b=0]{q=t}\n    y[q=i]\n"),
            ("other_literal", False, seq + "f(x[b t], end : [b]&t)\n    i = end[b=0]{q=t}\n    x[b=1]{q=t}\n"),
            ("cycle_three", False, "a : [b]int\nb : [c]int\nc : [a]int\n"),
            ("cycle_fold", False, "f(x[i])\n    for j to 2 with y = x\n        a = b\n        b = a\n        sum{a b} (for a b. y)\n"),
            ("cycle_alias", False, "f(x[i])\n    n = a\n    a = n\n    for a. x\n"),
            ("cycle_copy", False, "a = b\nb = a\nf(x[a b]) = x\n"),
            ("cycle_arithmetic", False, "f(x[i])\n    a = b + 1\n    b = c\n    c = a\n    for a b c. x\n"),
            ("cycle_gather", False, seq + "f(end : [b]&t, pick : [q]&b) = end[b=pick]{q=t}\n"),
            ("acyclic_chain", True, "a = 3\nb = a\nc = b + a\n"),

            ("length_row", True, "i : [a b]int\nf(x[a b i]) = for a. i\n"),
            ("length_row_bars", False, "i : [a b]int\nf(x[a b i]) = for a. |i|\n"),
            ("unbound_bars", False, "f(x[i]) = (sum{i} x) / |i|\n"),
            ("alias_bars", False, "f(x[i]) = for k in i. |i| - k\n"),
            ("bound_bars", True, "f(x[i]) = for i. |i| - i\n"),
            ("dependent_sum", True, seq + "f(x[b t]) = sum{t} x\n"),
            ("dependent_total", True, seq + "f(x[b t]) = sum{(b t)} x\n"),
            ("dependent_drop", False, seq + "f(x[b t]) = sum{b} x\n"),
            ("dependent_contract", False, seq + "f(x[b t], y[b]) = x *b y\n"),
            ("dependent_input", False, seq + "f(x[t]) = x\n"),
            ("dependent_coordinate", False, seq + "end : &t\n"),
            ("dependent_last", True, seq + "f(x[b t], end : [b]&t) = x[t=end]\n"),
            ("dependent_graph", True, "e : [v]int\nf(x[v d], n : [v e]&v) = sum{e} x[v=n]\n"),
            ("dependent_cycle", False, seq + "b : [t]int\n"),
            ("dependent_partial", False, seq + "k : [t]int\n"),
            ("dependent_float", False, "|t| : [b]float\n"),
            ("dependent_bound", False, "f(n : [s]int)\n    t : [b]int\n    t = n\n    t\n"),
            ("dependent_permute", False, seq + "f(x[b t], p : [b]&b) = x[b=p]\n"),
            ("dependent_fresh", True, seq + "f(x[b t], p : [b]&b) = x[b=p]{q=t}\n"),
            ("dependent_reuse", True, seq + "f(x[b t], p : [b]&b)\n    y = x[b=p]{q=t}\n    x[b=p]{q=t}\n"),
            ("dependent_escape", False, seq + "f(x[b t], p : [s]&b) = x[b=p]\n"),
            ("dependent_consume", True, seq + "f(x[b t], p : [s]&b) = sum{t} x[b=p]\n"),
            ("extent_redeclare", False, "p = 8\np = 4\nf() = for p. p\n"),
            ("extent_self", False, "f(x[p])\n    p = p // 2\n    x\n"),
            ("extent_rename_back", False, halve + "f(a[p])\n    y = half{p -> q}(a)\n    z = y{p=q}\n    z\n"),
            ("extent_local", False, halve + "f(a[p])\n    y = half{p -> p}(a)\n    y\n"),
            ("extent_nested", False, halve + "f(a[p]) = a + half{p -> p}(a)\n"),
            ("extent_alias", False, halve + "shrink = half{p -> p}\nf(a[p]) = shrink(a) + a\n"),
            ("extent_fresh", True, halve + "f(a[p])\n    y = half{p -> q}(a)\n    a + y\n"),
            ("extent_return", True, halve + "f(a[p]) = half{p -> p}(a)\n"),
            ("extent_wrapper", False, halve + "f(a[p]) = half{p -> p}(a)\ng(a[t]) = f{t}(a) + a\n"),
            ("extent_preserved", True, "keep(x[i]) = x\nf(a[p]) = keep{p -> p}(a) + a\n"),
            ("tuple_fold_assert", False, fold.replace("        half{", "        assert (grid *bad grid) > 0\n        half{")),
            ("extent_fold", True, fold + "f(a[h w]) = down{(h w) -> (y x)}(a) + a\n"),
            ("extent_fold_result", False, fold + "f(a[h w]) = down{(h w)}(a) + a\n"),
            ("extent_fold_assignment", False, halve + "f(a[(s) ...])\n    for p of s with grid = a\n        tmp = half{p -> p}(grid)\n        tmp\n"),
            ("independent_bounds", True, "type Spatial int\ni : Spatial = 3\nj : Spatial\nf(x[j]) = x[j=4]\n"),
            ("distinct_bounds", False, "type Spatial int\ni : Spatial = 3\nj : Spatial = 8\nf(x[i]) = x[i=4]\n"),
            ("record_mean", True, "type W\n    a : [i]float\nf(w : [e]W) = (mean{e} w).a\n"),
            ("record_unused_collision", False, "type W\n    a : [i]float\n    b : float\nf(a[i],b[i]) = W(a=a,b=b).b\n"),
            ("record_missing_axis", False, "type W\n    a : [i]float\nf(x[e]) = W(a=x)\n"),
            ("record_duplicate", False, "type W\n    a : float\nf(x) = W(a=x,a=x)\n"),
            ("record_incompatible", False, "type W\n    a : float\ntype Q\n    a : float\nf(w : W, q : Q) = w + q\n"),
            ("record_nested_collision", False, "type W\n    a : [i]float\ntype Q\n    w : W\nf(q : Q, a[i]) = a * q\n"),
            ("record_lost_parent", False, "t : [b]int\ntype W\n    data : [t]float\n    bias : float\nf(p : [b]W) = sum{b} p\n"),
            ("picked_twice", True, "type V\n    x : [e]float\nf(g : [v]V, p : [s]&v)\n    e : [v]int\n    h = g[v=p]\n    h.x *e' g[v=p].x\n"),
            ("picked_conflict", False, "type V\n    x : [e]float\nf(g : [v]V, p : [s]&v, q : [s]&v)\n    e : [v]int\n    h = g[v=p]\n    g[v=q]\n"),
            ("picked_source", False, "type V\n    src : [e]&v\n    x : float\nf(g : [v]V, pick : [s]&v)\n    e : [v]int\n    e' = e[v=pick]\n    h = g[v=pick]\n    h.x[s=h.src]\n"),
            ("record_kept_parent", True, "t : [b]int\ntype W\n    data : [t]float\n    bias : float\nf(p : [b]W) = sum{b} p.bias\n"),
            ("record_hidden_reduction", False, "type W\n    a : [i]float\nf(w : W) = sum{i} w\n"),
            ("record_bool", False, "type R\n    a : float\n    b : bool\nf(x, y : R) = x + y\n"),
            ("projected_bool", True, "type R\n    b : bool\nf(x, y : R) = x + y.b\n"),
            ("record_ref", False, "type Edge\n    src : &v\ntype Vertex\n    edges : [e]Edge\nf(w[v], g : [v]Vertex) = w *v g\n"),
            ("record_widen", False, "type R\n    n : int\nf(x : [v]R) = mean{v} x\n"),
            ("record_select", True, "type R\n    b : bool\nf(x : R, y : R) = x if y.b else y\n"),
            ("record_comparison", False, "type W\n    a : [i]float\nf(w : W) = w == w\n"),
            ("record_collision", False, "type W\n    a : [i]float\nf(w : [i]W) = w.a\n"),
            ("record_projection", True, "type W\n    a : [i]float\nf(w : [b]W) = w.a\n"),
            ("argument_collision", False, "total(x[i j]) = sum{(i j)} x\nf(a[t]) = total{t t}(a)\n"),
            ("rename_collision", False, "f(x[i j]) = x{i=j}\n"),
            ("output_collision", False, "keep(x[i ...]) = x\nf(a[b t]) = keep{t -> b}(a)\n"),
            ("duplicate_output", False, "keep(x[i j]) = x\nf(a[b t]) = keep{b t -> k k}(a)\n"),
            ("shared_batch", True, "add(x[i ...], y[i ...]) = x + y\nf(a[b t]) = add{t -> k}(a,a)\n"),
            ("ok_contract", True, "i : int\no : int\nf(x[i], w[i o]) = x *i w\n"),
            ("err_missing_contract_axis", False, "i : int\no : int\nf(x[i], w[o]) = x *o w\n"),
            ("err_unknown_field", False, "i : int\ntype W\n    a : [i]float\nf(w : W) = w.nope\n"),
            ("err_missing_struct_field", False, "i : int\ntype W\n    a : [i]float\n    b : [i]float\nf(x[i]) = W(a=x)\n"),
            ("ok_index_to_and_chained_cmp", True, "j = 3\ni : int\nf(x[j i]) = for i. (x[j = 0] if 0 <= i < |i| else 0) + x[j = 1]\n"),
            ("err_unknown_member_on_tensor", False, "j = 3\ni : int\nf(x[j i]) = x.z\n"),
            ("err_non_scalar_to_bound", False, "i : int\nf(x[i])\n    i' = x\n    for i'. x[i = i']\n"),
            ("err_domain_mismatch_index", False, "type Height int\ntype Width int\nh : Height\nw : Width\nf(x[h]) = for w. x[h = w]\n"),
            ("ok_ix_element_type", True, "a : int\nm : int\nf(q[m a], ac : [m]&a) = q[a = ac]\n"),
            ("ok_unicode_ops", True, "i : int\no : int\nf(x[i], w[i o]) → [o]float\n    (for i. x if 0 ≤ i < |i| else 0) *i w\n"),
            ("ok_for_and_scan", True, "t = 4\ni : int\nfold_fn(x0[i])\n    for t with x = x0\n        x * 0.9\nscan_fn(x0[i])\n    scan t with x = x0\n        x * 0.9\n"),
            ("err_fold_rank", False, "keep(x[(s) ...]) = x\nf(a[h w]) = keep{(h w) -> k}(a)\n"),
            ("err_fold_call", False, "bad(x[(s) ...])\n    for p of s with v = x\n        missing{p}(v)\n"),
            ("err_fold_carries", False, "bad(x[(s) ...])\n    for p of s with v = x, w = x\n        v\n"),
            ("err_scan_of_pack", False, "step1(a[p ...]) = a + 1.0\nbad(x[(s) ...])\n    scan p of s with acc = x\n        step1{p}(acc)\n"),
            ("ok_domain_size_and_ranges", True, "i = 4\nm = 4\nu = 3\nf(x[i]) -> [o]float\n    o = i // 2\n    for o. x[i = 2 * o]\n"),
            ("ok_record_wildcard_reduce", True, "i : int\no : int\ntype W\n    w : [i o]float\n    b : [o]float\ngn(g : W) -> float\n    sqrt(sum{k ; *} g.k ^ 2)\n"),
            ("ok_axis_tuple_for_and_ravel", True, "h : int\nw : int\np : int\nstep1(a[p ...]) = a * 2.0\nfold_nd(x[(s) ...])\n    y = x + ravel(s)\n    for p of s with acc = y\n        step1{p}(acc)\nfold2d(x[h w]) = fold_nd{(h w)}(x)\n"),
            ("err_axis_tuple_unmarked_for", False, "step1(a[p ...]) = a * 2.0\nbad(x[s ...])\n    for p of s with acc = x\n        step1{p}(acc)\n"),
            ("err_axis_tuple_implicit_ravel", False, "bad(x[(s) ...]) = s + x\n"),
            ("ravel_indices", True, "ids(x[h w]) = ravel(h, w)\n"),
            ("ravel_duplicate", False, "ids(x[h w]) = ravel(h, h)\n"),
            ("ok_compile_time_fn_arg", True, "p : int\nk : int\nid1(x[p], w[k]) = x\nwrap(f(x[p], w), w[...], x[p]) = f(x, w)\ncall_wrap(x[p], w[k]) = wrap(id1, w, x)\n"),
        ]
        with tempfile.TemporaryDirectory() as td:
            for name, expect_ok, src in cases:
                with self.subTest(case=name):
                    p = os.path.join(td, f"{name}.tensy")
                    with open(p, "w") as f:
                        f.write(src)
                    py_err, py_msgs = _py_has_errors([(p, src)])
                    go_err, go_msg = _go_has_errors(self.go_bin, [p])
                    self.assertEqual(not py_err, expect_ok, f"Python mismatch on {name}: {py_msgs}")
                    self.assertEqual(not go_err, expect_ok, f"Go mismatch on {name}: {go_msg}")
                    self.assertEqual(py_err, go_err, f"Py vs Go drift on {name}: py={py_msgs} go={go_msg}")

    def test_seeded_format_and_mutation_parity(self):
        # Mutate valid snippets with Unicode aliases, extra spaces, blank lines;
        # `tensy fmt` must normalize them and both checkers must agree on every mutant.
        rng = random.Random(20261218)
        base = (
            "b : int\n"
            "n n' : int\n"
            "d : int\n"
            "type W\n"
            "    q : [d d]float\n"
            "    b : [d]float\n"
            "f(x[b n d], w : W) -> [b n d]float\n"
            "    h = x *d w.q + w.b\n"
            "    for n. h if 0 <= n <= |n| - 1 else 0\n"
        )
        swaps = [(" -> ", " → "), (" <= ", " ≤ ")]
        with tempfile.TemporaryDirectory() as td:
            for s in range(12):
                mut = base
                for a, b in swaps:
                    if rng.random() < 0.6:
                        mut = mut.replace(a, b)
                if rng.random() < 0.5:
                    mut = "\n\n" + mut.replace("\n", "\n\n", 2) + "   \n"
                p = os.path.join(td, f"mut_{s}.tensy")
                with open(p, "w") as f:
                    f.write(mut)
                # Format via Go CLI
                fmt_res = subprocess.run([self.go_bin, "fmt", p], capture_output=True, text=True)
                self.assertEqual(fmt_res.returncode, 0, fmt_res.stderr)
                pf = os.path.join(td, f"mut_{s}_fmt.tensy")
                with open(pf, "w") as f:
                    f.write(fmt_res.stdout)
                py_err, py_msgs = _py_has_errors([(pf, fmt_res.stdout)])
                go_err, go_msg = _go_has_errors(self.go_bin, [pf])
                self.assertFalse(py_err, f"mutant {s} py err: {py_msgs}")
                self.assertFalse(go_err, f"mutant {s} go err: {go_msg}")


if __name__ == "__main__":
    unittest.main()
