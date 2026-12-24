"""Tests for source-to-source reverse-mode AD (`tensy.ad`): check + compile + numerical verify."""

from contextlib import nullcontext
from importlib.util import find_spec
from itertools import product
import os
from pathlib import Path
import sys
import unittest

import numpy as np

from tensy import jaxshim
from tensy.ad import differentiate_function, expand_grads
from tensy.infer import analyze
from tensy.tojax import JaxCompiler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_REF = os.path.join(ROOT, "bench", "ref")
sys.path.insert(0, BENCH_REF)
import gpt2_numpy as g2  # noqa: E402
from tests.test_tojax import pack_gpt2_weights, run_shim  # noqa: E402


def _load_files(*rel_paths: str):
    return [(p, Path(os.path.join(ROOT, p)).read_text(encoding="utf-8")) for p in rel_paths]


def _compile_with_ad(rel_paths, fn_name, wrt_param, mode="auto"):
    return _compile_source_with_ad(_load_files(*rel_paths), fn_name, wrt_param, mode)


def _compile_source_with_ad(files, fn_name, wrt_param, mode="auto"):
    ad_src = differentiate_function(files, fn_name, wrt_param, mode=mode)
    # Generated Tensy MUST pass `tensy check` with zero errors!
    combined = files + [("ad_gen.tensy", ad_src)]
    an = analyze(combined)
    errs = [d for d in an.diags if d.severity == "error"]
    assert not errs, f"AD output for {fn_name}/{wrt_param} failed check:\n{ad_src}\nErrors: {errs}"
    # Compile combined Tensy to JAX (no `jax.grad` anywhere in the generated AD function!)
    py_src = JaxCompiler(an).compile()
    assert "jax.grad" not in py_src, "expected pure src->src backward pass with no jax.grad"
    ns: dict = {}
    with jaxshim.installed():
        exec(compile(py_src, f"{fn_name}_{wrt_param}_ad.py", "exec"), ns)
    return ad_src, ns


def _fd_vjp(fwd_fn, args, wrt_idx, dy=None, eps=1e-6):
    """Central finite-difference VJP (or scalar grad when dy is None) for numerical verification."""
    args = list(args)
    x = np.array(args[wrt_idx], dtype=float)
    grad = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        old = x[idx]
        x[idx] = old + eps
        args[wrt_idx] = x
        with jaxshim.installed():
            up = np.asarray(fwd_fn(*args), dtype=float)
        x[idx] = old - eps
        args[wrt_idx] = x
        with jaxshim.installed():
            dn = np.asarray(fwd_fn(*args), dtype=float)
        x[idx] = old
        diff = (up - dn) / (2 * eps)
        grad[idx] = float(diff) if dy is None else float(np.sum(diff * dy))
    return grad


class TestSourceToSourceAD(unittest.TestCase):
    def test_smallest_routes_gradients_through_renamed_axes(self):
        src = """choose(x[j ...], score[j ...])
    pick = smallest{j → j'}(score, 2)
    sum{j'} x[j=pick]
cost(x[b t], score[b t]) = sum{b} choose{t}(x, score)
"""
        files = _load_files("examples/stdlib.tensy") + [("choose.tensy", src)]
        _, ns = _compile_source_with_ad(files, "cost", "x")
        score = np.array([[4., 1., 2.], [0., 2., 1.]])
        got = run_shim(ns["cost_grad_x"], np.ones_like(score), score)
        np.testing.assert_array_equal(got, [[0, 1, 1], [1, 0, 1]])

    def test_batched_tuple_gather_accumulates_repeated_coordinates(self):
        src = """take(x[b h w], pick : [b s](&h, &w)) = x[(h w)=pick]
cost(x[b h w], pick : [b s](&h, &w)) = sum{(b s)} take(x, pick)
"""
        _, ns = _compile_source_with_ad([("coords.tensy", src)], "cost", "x")
        self.assertIn("_scatter_add", ns["cost_grad_x"].__code__.co_names)
        x = np.arange(12.).reshape(2, 2, 3)
        pick = (np.array([[0, 1, 0], [1, 1, 1]]), np.array([[2, 0, 2], [1, 1, 2]]))
        with jaxshim.installed():
            self.assertEqual(ns["cost"](x, pick), 38)
            np.testing.assert_array_equal(ns["cost_grad_x"](x, pick),
                                          [[[0, 0, 2], [1, 0, 0]], [[0, 0, 0], [0, 2, 1]]])

    def _verify_vjp(self, rel_paths, fn_name, wrt_param, wrt_idx, args, seed=0, tol=1e-6):
        _, ns = _compile_with_ad(rel_paths, fn_name, wrt_param, mode="vjp")
        with jaxshim.installed():
            out = np.asarray(ns[fn_name](*args), dtype=float)
        rng = np.random.default_rng(seed)
        dy = rng.normal(0, 1, out.shape)
        with jaxshim.installed():
            got = np.asarray(ns[f"{fn_name}_vjp_{wrt_param}"](*args, dy), dtype=float)
        want = _fd_vjp(ns[fn_name], args, wrt_idx, dy=dy)
        self.assertEqual(got.shape, want.shape)
        self.assertLess(float(np.abs(got - want).max()), tol, f"{fn_name} w.r.t. {wrt_param}")

    def test_jem2_matches_modular_loss_and_weight_derivative(self):
        paths = ["examples/stdlib.tensy", "examples/vit3d.tensy",
                 "examples/jem.tensy", "examples/jem2.tensy"]
        _, ns = _compile_with_ad(paths, "jem2", "w")
        types = analyze(_load_files(*paths)).types
        rng = np.random.default_rng(42)
        sizes = dict(b=2, ch=1, vz=4, vy=4, vx=6, pz=2, py=2, px=2, gz=2, gy=2, gx=3,
                     dim=12, h=2, c=6, f=16, l=2, reg=1, proto=8, tgt=2, str=2, sdim=4,
                     hid=12, bot=6, j=3)
        sizes["hid'"] = 12

        def make(elem, shape=()):
            if elem in types:
                return {k: make(v.elem, shape + tuple(sizes[a] for a in v.axes))
                        for k, v in types[elem].fields.items()}
            if elem == "bool":
                return rng.random(shape) < .5
            if elem == "int":
                return np.zeros(shape, dtype=np.int64)
            return rng.normal(size=shape) * .2

        w, teacher, data = map(make, ("JemW", "TeachW", "JemIn"))
        data["lt"][:] = [1, 2]
        data["ls"][:] = [0, 1]
        data["so"]["x"][:] = [1, -1]
        args = teacher, data, 1000
        self.assertAlmostEqual(run_shim(ns["jem2"], w, *args), run_shim(ns["jem"], w, *args))

        # The EMA teacher supplies targets only, even when it shares student weights.
        for fn in ("jem", "jem2"):
            src, teacher_ns = _compile_with_ad(paths, fn, "tw")
            self.assertNotIn("residreg", src)
            frozen = run_shim(teacher_ns[fn + "_grad_tw"], w, w["core"], data, 1000)
            for leaf in jaxshim._leaves(frozen):
                np.testing.assert_array_equal(leaf, 0)

        # Perturb every weight, including the layers used by both loss branches.
        grad = run_shim(ns["jem2_grad_w"], w, *args)
        direction = jaxshim.tree_map(lambda x: rng.normal(size=x.shape) * .01, w)
        products = jaxshim.tree_map(lambda g, v: np.vdot(g, v), grad, direction)
        expected = sum(jaxshim._leaves(products))

        def loss(delta):
            weights = jaxshim.tree_map(lambda x, v: x + delta * v, w, direction)
            return run_shim(ns["jem2"], weights, *args)

        eps = 1e-5
        self.assertAlmostEqual(expected, (loss(eps) - loss(-eps)) / (2 * eps), places=7)

    def test_softmax_and_xent(self):
        rng = np.random.default_rng(1)
        x = rng.normal(0, 1, (6,))
        self._verify_vjp(["examples/stdlib.tensy"], "softmax", "x", 0, [x])

        # Scalar grad for `xent` w.r.t. `z`
        _, ns = _compile_with_ad(["examples/stdlib.tensy"], "xent", "z", mode="grad")
        z = rng.normal(0, 1, (7,))
        y = 3
        with jaxshim.installed():
            got = np.asarray(ns["xent_grad_z"](z, y), dtype=float)
        want = _fd_vjp(ns["xent"], [z, y], 0, dy=None)
        self.assertLess(float(np.abs(got - want).max()), 1e-6)

    def test_layernorm_and_rmsnorm(self):
        rng = np.random.default_rng(2)
        x = rng.normal(0, 1, (8,))
        g = 1.0 + rng.normal(0, 0.2, (8,))
        sh = rng.normal(0, 0.2, (8,))
        for idx, wrt in enumerate(("x", "g", "sh")):
            self._verify_vjp(["examples/stdlib.tensy"], "layernorm", wrt, idx, [x, g, sh, 1e-5])
        for idx, wrt in enumerate(("x", "g")):
            self._verify_vjp(["examples/stdlib.tensy"], "rmsnorm", wrt, idx, [x, g, 1e-5])

    def test_attn_and_attn_masked(self):
        rng = np.random.default_rng(3)
        q = rng.normal(0, 0.5, (4, 5))
        k = rng.normal(0, 0.5, (6, 5))
        v = rng.normal(0, 0.5, (6, 7))
        for idx, wrt in enumerate(("q", "k", "v")):
            self._verify_vjp(["examples/stdlib.tensy"], "attn", wrt, idx, [q, k, v])

        mk = np.tril(np.ones((4, 4), dtype=bool))
        k4 = rng.normal(0, 0.5, (4, 5))
        v4 = rng.normal(0, 0.5, (4, 7))
        for idx, wrt in enumerate(("q", "k", "v")):
            self._verify_vjp(["examples/stdlib.tensy"], "attn_masked", wrt, idx, [q, k4, v4, mk])

    def test_gelu_gelutanh_and_gram(self):
        rng = np.random.default_rng(4)
        self._verify_vjp(["examples/stdlib.tensy"], "gelu", "x", 0, [0.73])
        self._verify_vjp(["examples/stdlib.tensy"], "gelutanh", "x", 0, [-0.42])

        u = rng.normal(0, 1, (4, 3))
        self._verify_vjp(["examples/stdlib.tensy"], "gram", "u", 0, [u])

    def test_conv_maxpool_and_upconv(self):
        rng = np.random.default_rng(5)
        x = rng.normal(0, 1, (8, 3))
        w = rng.normal(0, 0.5, (3, 3, 4))
        self._verify_vjp(["examples/stdlib.tensy"], "conv", "x", 0, [x, w])
        self._verify_vjp(["examples/stdlib.tensy"], "conv", "w", 1, [x, w])

        y = rng.normal(0, 1, (8,))
        self._verify_vjp(["examples/stdlib.tensy"], "maxpool", "y", 0, [y])

        xo = rng.normal(0, 1, (4, 3))
        wu = rng.normal(0, 0.5, (2, 3, 5))
        bs = rng.normal(0, 0.2, (5,))
        for idx, wrt in enumerate(("x", "w", "bs")):
            self._verify_vjp(["examples/stdlib.tensy"], "upconv", wrt, idx, [xo, wu, bs])

    def test_vit3d_mlp(self):
        rng = np.random.default_rng(6)
        x = rng.normal(0, 1, (6,))
        wa = rng.normal(0, 0.3, (6, 10))
        ba = rng.normal(0, 0.1, (10,))
        wb = rng.normal(0, 0.3, (10, 6))
        bb = rng.normal(0, 0.1, (6,))
        for idx, wrt in enumerate(("x", "wa", "ba", "wb", "bb")):
            self._verify_vjp(["examples/stdlib.tensy", "examples/vit3d.tensy"], "mlp", wrt, idx, [x, wa, ba, wb, bb])

    def test_full_gpt2_grad_and_adamw_training_pure_src_to_src(self):
        """Desugar `grad{p}(gptloss)` in examples/gpt2.tensy to pure Tensy (ZERO jax.grad!),
        check it statically, compile to JAX, and verify bit-for-bit against gpt2_numpy's hand-written backprop!"""
        files = _load_files("examples/stdlib.tensy", "examples/gpt2.tensy")
        expanded = expand_grads(files)
        # No `grad{` left anywhere in expanded Tensy source!
        for _, src in expanded:
            self.assertNotIn("grad{", src)

        # Must pass `tensy check` cleanly!
        an = analyze(expanded)
        errs = [d for d in an.diags if d.severity == "error"]
        self.assertEqual(errs, [], f"check errors in expanded gpt2:\n{errs}")

        # Compile to JAX and confirm ZERO `jax.grad` calls exist in emitted Python!
        py_src = JaxCompiler(an).compile()
        self.assertNotIn("jax.grad", py_src)
        # Verify AD optimizations: single combined block VJP, single-forward gptloss_grad_p, O(N*D) scatter-add
        self.assertIn("def gptblock_vjp_x_p(", py_src)
        self.assertNotIn("def gptblock_vjp_x(", py_src)
        self.assertNotIn("def gptblock_vjp_p(", py_src)
        self.assertNotIn("def gpt2_vjp_p(", py_src)
        grad_fn = py_src[py_src.index("def gptloss_grad_p("):]
        self.assertNotIn("gpt2(", grad_fn)
        self.assertIn("_scatter_add(", grad_fn)

        ns: dict = {}
        with jaxshim.installed():
            exec(compile(py_src, "gpt2_expanded_ad.py", "exec"), ns)

        # 1. Verify exact gradient of `gptloss` w.r.t. every leaf of `GptW` (`< 1e-12` vs gpt2_numpy!)
        p = g2.init(V=11, N=6, M=8, H=2, C=4, F=16, L=2)
        rng = np.random.default_rng(1)
        tk, y = rng.integers(0, 11, (2, 6)), rng.integers(0, 11, (2, 6))
        _, want_grad_flat = g2.gptloss(p, tk, y)
        want_grad = pack_gpt2_weights(want_grad_flat)
        with jaxshim.installed():
            got_grad = ns["gptloss_grad_p"](pack_gpt2_weights(p), tk, y)

        def max_diff(a, b):
            if isinstance(a, dict):
                return max(max_diff(a[k], b[k]) for k in a)
            return float(np.abs(np.asarray(a) - np.asarray(b)).max())

        self.assertLess(max_diff(got_grad, want_grad), 1e-12)

        # 2. Verify full 3-step AdamW `gpttrain` with ZERO jax.grad (`< 1e-12` vs gpt2_numpy!)
        p_tr = g2.init(V=11, N=6, M=8, H=2, C=4, F=16, L=2)
        tk_tr = rng.integers(0, 11, (3, 2, 6))
        y_tr = rng.integers(0, 11, (3, 2, 6))
        want_p_flat, _ = g2.gpttrain(p_tr, tk_tr, y_tr)
        want_p = pack_gpt2_weights(want_p_flat)
        with jaxshim.installed():
            got_p = ns["gpttrain"](pack_gpt2_weights(p_tr), tk_tr, y_tr)
        self.assertLess(max_diff(got_p, want_p), 1e-12)


SQUARE = "err(w[d], x[d], y) = (x *d w - y)^2\n"


class TestGradientCalls(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.w, self.x, self.y = rng.normal(size=4), rng.normal(size=(3, 4)), rng.normal(size=3)
        self.per_example = 2 * (self.x @ self.w - self.y)[:, None] * self.x

    # Run `f` through jax.grad and through the expanded source, on the stand-in and on JAX when installed.
    def check(self, src, args, want):
        files = [("grad.tensy", src)]
        backends = [jaxshim.installed] + [nullcontext] * bool(find_spec("jax"))
        for sources, backend in product((files, expand_grads(files)), backends):
            ns: dict = {}
            with backend():
                exec(JaxCompiler(analyze(sources)).compile(), ns)
                got = ns["f"](*args)
            for a, b in zip(got, want) if isinstance(want, tuple) else [(got, want)]:
                self.assertEqual(np.shape(a), np.shape(b))
                np.testing.assert_allclose(a, b, atol=1e-5)

    def test_loop_indices_map_the_gradient(self):
        args = self.w, self.x, self.y
        sig = SQUARE + "f(w[d], x[b d], y[b])"
        self.check(sig + " → [b d] = for b. grad{w}(err)(w, x, y)\n", args, self.per_example)
        self.check(sig + " → [d] = sum{b} grad{w}(err)(w, x, y)\n", args, self.per_example.sum(0))

    def test_each_example_can_have_its_own_weights(self):
        w = np.stack([self.w, 2 * self.w, -self.w])
        want = 2 * ((self.x * w).sum(1) - self.y)[:, None] * self.x
        self.check(SQUARE + "f(w[b d], x[b d], y[b]) → [b d] = for b. grad{w}(err)(w, x, y)\n", (w, self.x, self.y), want)

    ## Every loss is sum(x * w^2) or, for a record, sum(x * w * c), written through tuples and records.
    def test_gradients_reach_tuple_items_and_record_fields(self):
        head = "two(w[d ...], x[d ...]) = (x * w, w)\nloss(w[d], x[b d])\n    (a, s) = "
        tail = "\n    sum{(b d)} a * s\nf(w[d], x[b d]) → [d] = grad{w}(loss)(w, x)\n"
        for pair in ("(x * w, w)", "two(w, x)", "for b. (x * w, w)", "for b. two(w, x)", "(x * w, w) if sum{d} w^2 > 0 else (w, x)"):
            with self.subTest(pair=pair):
                self.check(head + pair + tail, (self.w, self.x), 2 * self.w * self.x.sum(0))
        head = "type P\n    w : [d]float\n    c : float\nloss(p : P, x[b d])\n    "
        tail = "\nf(p : P, x[b d])\n    g = grad{p}(loss)(p, x)\n    (g.w, g.c)\n"
        for body in ("q = for b. p\n    sum{(b d)} x * q.w * q.c", "q = p * 2\n    sum{(b d)} x * q.w * q.c / 4",
                     "(q, c) = for b. (p, p.c)\n    sum{(b d)} x * q.w * c", "sum{(b d)} x * p.w * p.c + 0 * sum{d} p.w"):
            with self.subTest(body=body):
                self.check(head + body + tail, ({"w": self.w, "c": 0.5}, self.x), (0.5 * self.x.sum(0), (self.x @ self.w).sum()))

    def test_scalar_loss(self):
        src = "err(w, a) = (w * a)^2\nf(w, a[b]) → [b] = for b. grad{w}(err)(w, a)\n"
        self.check(src, (0.5, self.y), self.y**2)

    def test_broadcast_loss_returns_values_and_gradients(self):
        src = "err(w[d ...], x[d ...], y[...]) = (x *d w - y)^2\nf(w[d], x[b d], y[b])\n    (l, g) = value_and_grad{w}(err)(w, x, y)\n    (l, g)\n"
        self.check(src, (self.w, self.x, self.y), ((self.x @ self.w - self.y)**2, self.per_example))

    def test_gradient_keeps_the_names_of_a_transposed_argument(self):
        src = "err(w[d e], x[d]) = sum{e} (x *d w)^2\nf(w[e d], x[d]) → [e d] = grad{w}(err)(w, x)\n"
        w = np.stack([self.w, self.w + 1, self.w - 1])
        self.check(src, (w, self.x[0]), 2 * (w @ self.x[0])[:, None] * self.x[0])

    def test_gradients_beside_packed_rows(self):
        sig = "f(w[d], x[v d], y[v], s[v e]) → [v d]\n    e : [v]int\n"
        ns: dict = {}
        with jaxshim.installed():
            exec(JaxCompiler(analyze([("rows.tensy", SQUARE + sig + "    (sum{e} s) * (for v. grad{w}(err)(w, x, y))\n")])).compile(), ns)
            got = ns["f"](self.w, self.x, self.y, np.array([1., 2., 3., 4.]), _rows=ns["pack_rows"]([2, 1, 1]))
        np.testing.assert_allclose(got, np.array([3, 3, 4])[:, None] * self.per_example, atol=1e-6)

    # A loss over the packed rows themselves must never return the loss as if it were the gradient.
    def test_gradients_over_packed_rows_are_an_error(self):
        src = "err(w, a[e]) = (w * sum{e} a)^2\nf(w, s[v e]) → [v]\n    e : [v]int\n    for v. grad{w}(err)(w, s)\n"
        ns: dict = {}
        with jaxshim.installed():
            exec(JaxCompiler(analyze([("rows.tensy", src)])).compile(), ns)
            with self.assertRaisesRegex(NotImplementedError, "cannot differentiate 'err' over packed rows"):
                ns["f"](0.5, np.array([1., 2., 3., 4.]), _rows=ns["pack_rows"]([2, 1, 1]))


if __name__ == "__main__":
    unittest.main()
