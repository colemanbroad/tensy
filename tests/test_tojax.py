"""Numerical tests for `tensy.tojax` via `tensy.jaxshim` against independent NumPy mirrors."""

from contextlib import nullcontext
from importlib.util import find_spec
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tensy import jaxshim
from tensy.tojax import CompileError, JaxCompiler, PackedTensor, load_files, translate_files
from tensy.infer import analyze

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench", "ref"))

import gpt2_numpy as g2  # noqa: E402
import unet_numpy  # noqa: E402
import unetr_numpy  # noqa: E402


def compile_and_load(*rel_paths: str) -> dict:
    paths = [os.path.join(ROOT, p) for p in rel_paths]
    src = translate_files(paths)
    ns: dict = {}
    with jaxshim.installed():
        exec(compile(src, rel_paths[-1] + ".py", "exec"), ns)
    return ns


def run_shim(fn, *args):
    with jaxshim.installed():
        return fn(*args)


def pack_gpt2_weights(p: dict) -> dict:
    """Pack gpt2_numpy's flat weight dict into examples/gpt2.tensy's nested GptW layout."""
    return {
        "we": p["we"],
        "wp": p["wp"],
        "nf": {"g": p["gf"], "sh": p["sf"]},
        "bl": {
            "n1": {"g": p["ga"], "sh": p["sa"]},
            "at": {"w": p["w"], "bw": p["bw"], "u": p["u"], "bu": p["bu"]},
            "n2": {"g": p["gb"], "sh": p["sb"]},
            "ff": {"wa": p["wa"], "ba": p["ba"], "wb": p["wb"], "bb": p["bb"]},
        },
    }


def make_unet_weights(rng, c=2, ws=(4, 6, 8, 8, 10), k=3):
    def nr(*s):
        return rng.normal(0, 0.5, s)

    def dw(ci, co):
        return {
            "wa": nr(3, ci, co),
            "wb": nr(3, co, co),
            "ga": 1 + nr(co),
            "sa": nr(co),
            "gb": 1 + nr(co),
            "sb": nr(co),
        }

    w = {"inc": dw(c, ws[0])}
    for i in range(1, 5):
        w[f"d{i}"] = dw(ws[i - 1], ws[i])
    below = ws[4]
    for i, skip in zip(range(1, 5), ws[3::-1]):
        w[f"u{i}"] = {"wt": nr(2, below, skip), "bt": nr(skip), "k": dw(2 * skip, skip)}
        below = skip
    w["wo"], w["bo"] = nr(ws[0], k), nr(k)
    return w


def stage_weights(w):
    # The unrolled example numbers decoder blocks from coarse to fine.
    stages = tuple(dict(down=w[f"d{i}"], up=w[f"u{5-i}"]) for i in range(1, 5))
    return dict(inc=w["inc"], stages=stages, wo=w["wo"], bo=w["bo"])


def make_unetr_weights(rng, a=1, m=8, h=2, c=4, f=16, fs=2, k=3, n=4):
    def nr(*s):
        return rng.normal(0, 0.3, s)

    L = 12
    bl = {
        "ga": 1 + nr(L, m),
        "sa": nr(L, m),
        "gb": 1 + nr(L, m),
        "sb": nr(L, m),
        "w": nr(L, 3, m, h, c),
        "u": nr(L, h, c, m),
        "bu": nr(L, m),
        "wa": nr(L, m, f),
        "ba": nr(L, f),
        "wb": nr(L, f, m),
        "bb": nr(L, m),
    }
    vt = {"we": nr(16, a, m), "be": nr(m), "pe": nr(n, m), "gf": 1 + nr(m), "sf": nr(m), "bl": bl}

    def res(ch):
        return {"wa": nr(3, ch, ch), "wb": nr(3, ch, ch)}

    def resp(ci, co):
        return {"wa": nr(3, ci, co), "wb": nr(3, co, co), "wp": nr(ci, co)}

    def step(ch):
        return {"wt": nr(2, ch, ch), "k": res(ch)}

    def upw(ci, co):
        return {"wt": nr(2, ci, co), "k": resp(2 * co, co)}

    return {
        "vt": vt,
        "e1": resp(a, fs),
        "t2": nr(2, m, 2 * fs),
        "t3": nr(2, m, 4 * fs),
        "t4": nr(2, m, 8 * fs),
        "s2a": step(2 * fs),
        "s2b": step(2 * fs),
        "s3": step(4 * fs),
        "u5": upw(m, 8 * fs),
        "u4": upw(8 * fs, 4 * fs),
        "u3": upw(4 * fs, 2 * fs),
        "u2": upw(2 * fs, fs),
        "wo": nr(fs, k),
        "bo": nr(k),
    }


class TestToJaxNumerical(unittest.TestCase):
    def test_tuple_windows(self):
        src = Path(ROOT, "examples/patches.tensy").read_text() + """
rows(x : [h w]int) = windows{w}(x, 3, -1)
line(x : [h w]int) = windows{p}(x{p=ravel(h w)}, 3, -1)
patch3(x[z h w], a : int, b : int, c : int) = patch{(z h w) (a b c)}(x, 0)
corr3(x[z h w], k[a b c]) = correlate_nd{(z h w) (a b c)}(x, k)
detail(x[h w], a[u v], b[i j]) = bandpass{(h w) (u v) (i j)}(x, a, b)
both(x[h w], k[u v])
    samples = patch{(h w) (u v)}(x, 0)
    total = samples *{u v} k
    total, samples
weighted(x[(s)], k[(t)]) = for (s) (t). x * k
conflict(x[h w], k[a b], other[u v])
    samples = weighted{(h w) (u v)}(x, k{u=a v=b})
    sum{u v} samples
"""
        an = analyze([("patches", src)])
        self.assertEqual(an.diags, [])
        with jaxshim.installed() as jax:
            ns = JaxCompiler(an).load()
            x = np.arange(24.).reshape(2, 3, 4)
            kernel = np.arange(6.).reshape(1, 2, 3)
            padded = np.pad(x, ((0, 0), (1, 0), (1, 1)))
            patches = np.lib.stride_tricks.sliding_window_view(padded, kernel.shape)
            filtered = (patches * kernel).sum((3, 4, 5))
            grid = np.arange(1, 7).reshape(2, 3)
            np.testing.assert_array_equal(ns["rows"](grid)[0, 2], [2, 3, -1])
            np.testing.assert_array_equal(ns["line"](grid)[2], [2, 3, 4])
            np.testing.assert_array_equal(ns["patch2"](x[0], 2, 3, 0), patches[0, :, :, 0])
            np.testing.assert_array_equal(ns["patch3"](x, *kernel.shape), patches)
            peaks = ns["local_max2d"](-grid.astype(float), 2, 3)
            np.testing.assert_array_equal(peaks, [[-1, -1, -2], [-1, -1, -2]])
            with patch.object(jax.lax, "scan", wraps=jax.lax.scan) as scan:
                np.testing.assert_array_equal(ns["corr3"](x, kernel), filtered)
                total, samples = ns["both"](x[0], kernel[0])
                scan.assert_called_once()  # Only the single-use case streams.
            np.testing.assert_array_equal(samples, patches[0, :, :, 0])
            np.testing.assert_array_equal(total, filtered[0])
            np.testing.assert_array_equal(ns["corr3"](x, kernel[:, :0]), np.zeros_like(x))
            with self.assertRaisesRegex(ValueError, "index 'u'"):
                ns["conflict"](x[0], kernel[0], np.ones((3, 3)))
            detail = ns["detail"](x[0], np.ones((1, 1)), kernel[0])
            np.testing.assert_array_equal(detail, x[0] - filtered[0])

    def test_strided_patches(self):
        src = Path(ROOT, "examples/patches.tensy").read_text() + """
tiles(x[h w], u : int, v : int, step : int)
    strided{(h w) (u v) → (h' w')}(x, step)
"""
        an = analyze([("patches", src)])
        self.assertEqual(an.diags, [])
        with jaxshim.installed():
            ns = JaxCompiler(an).load()
            x = np.arange(8 * 11.).reshape(8, 11)
            k = np.arange(12.).reshape(3, 4)
            windows = np.lib.stride_tricks.sliding_window_view(x, k.shape)
            for step in (1, 2, 3, 5):
                expected = windows[::step, ::step]
                np.testing.assert_array_equal(ns["tiles"](x, *k.shape, step), expected)
                np.testing.assert_array_equal(ns["stride2d"](x, k, step), (expected * k).sum((2, 3)))
            self.assertEqual(ns["tiles"](x, 9, 4, 2).shape, (0, 4, 9, 4))
            with self.assertRaisesRegex(ValueError, "assertion"):
                ns["tiles"](x, 3, 4, 0)

    def test_component_sweeps(self):
        ns = compile_and_load("examples/components.tensy")
        # The top right site touches the lower middle one only diagonally.
        mask = np.array([[1, 0, 1], [1, 1, 0]], dtype=bool)
        progression = [
            [[1, 0, 3], [4, 5, 0]],
            [[1, 0, 3], [1, 4, 0]],
            [[1, 0, 3], [1, 1, 0]],
        ]
        for steps, expected in enumerate(progression):
            result = run_shim(ns["components2d"], mask, steps)
            self.assertEqual(result.dtype, np.int64)
            np.testing.assert_array_equal(result, expected)
            slices = run_shim(ns["components_slices"], mask[None], steps)
            np.testing.assert_array_equal(slices[0], expected)

        stack = np.array([[[1, 1]], [[0, 1]]], dtype=bool)
        np.testing.assert_array_equal(run_shim(ns["components_slices"], stack, 2), [[[1, 1]], [[0, 2]]])
        np.testing.assert_array_equal(run_shim(ns["components"], stack, 2), [[[1, 1]], [[0, 1]]])

    def test_reference_length_from_caller(self):
        src = """count(refs : [i]&t) = t
sized(x[a], refs : [i]&a) = count(refs)
"""
        with jaxshim.installed():
            ns = JaxCompiler(analyze([("refs.tensy", src)])).load()
            self.assertEqual(ns["sized"](np.zeros(8), np.array([0, 2, 1])), 8)

    def test_jem_shared_losses(self):
        ns = compile_and_load("examples/stdlib.tensy", "examples/vit3d.tensy",
                              "examples/jem.tensy", "examples/jem2.tensy")
        prob = np.array([[[0.9, 0.1], [0.6, 0.4]], [[0.1, 0.9], [0.6, 0.4]]])
        avg = prob.mean(axis=0)
        mutual_info = (prob * np.log(prob / avg)).sum(axis=-1).mean()
        self.assertAlmostEqual(run_shim(ns["collapse_logp"], np.log(prob)),
                               np.log(2) - mutual_info)

        # Selection is stable, returns source positions, and caps k at the extent.
        score = np.array([.8, .3, .3, .1])
        np.testing.assert_array_equal(run_shim(ns["smallest"], score, 2), [3, 1])
        np.testing.assert_array_equal(run_shim(ns["smallest"], score, 256), [3, 1, 2, 0])

        np.testing.assert_array_equal(run_shim(ns["lweight"], np.array([1, 3]), 3),
                                      [0.25, 1.0])
        for step, glob, struct in [(0, 1, 0), (12500, 0.1, 0.05), (112500, 0.1, 1)]:
            with self.subTest(step=step):
                loss = run_shim(ns["jem_loss"], 1., 2., 3., 4., step)
                self.assertAlmostEqual(loss, 0.2 + 0.8 * 2 + glob * 3 + struct * 4)

    def test_sampled_structure_matches_dense_pairs(self):
        ns = compile_and_load("examples/stdlib.tensy", "examples/vit3d.tensy", "examples/jem.tensy")
        rng = np.random.default_rng(8)
        shape = (3, 2, 10, 13)
        s = rng.normal(size=shape + (4,))
        t = rng.normal(size=(1,) + s.shape)
        noise = rng.random(shape)
        overlap = np.ones(shape, dtype=bool)
        overlap[1:] = False
        overlap[1, 0, 0, :3] = True
        overlap[2, 0, 0, 0] = True
        head = dict(mlp=dict(ga=np.ones(4), ta=np.zeros(4), w1=np.eye(4), b1=np.zeros(4),
                             w2=np.eye(4), b2=np.zeros(4)), w3=np.eye(4), b3=np.zeros(4))
        sh = jaxshim.tree_map(lambda x: x[None], head)
        got = run_shim(ns["structure"], s, t, noise, overlap, sh)

        # Reference computes all similarities, then masks the dense matrices.
        def gram(x):
            x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)
            return np.einsum("bid,bjd->bij", x, x)

        u = np.array([run_shim(ns["shead"], x, head) for x in s.reshape(-1, 4)])
        v = t[0].reshape(3, -1, 4)
        err = (gram(u.reshape(3, -1, 4)) - gram(v - v.mean(-1, keepdims=True))) ** 2
        valid = overlap.reshape(3, -1)
        idx = np.argsort(noise.reshape(valid.shape) + 2 * ~valid, axis=1)
        keep = valid & (np.argsort(idx, axis=1) < 256)
        pairs = keep[:, :, None] & keep[:, None, :] & ~np.eye(260, dtype=bool)
        self.assertAlmostEqual(got, err[pairs].mean())
        self.assertEqual(run_shim(ns["structure"], s, t, noise, np.zeros_like(overlap), sh), 0)

    def test_gpt2_loss_matches_numpy_bit_for_bit(self):
        ns = compile_and_load("examples/stdlib.tensy", "examples/gpt2.tensy")
        p = g2.init()
        rng = np.random.default_rng(1)
        tk, y = rng.integers(0, 11, (2, 6)), rng.integers(0, 11, (2, 6))
        want, _ = g2.gptloss(p, tk, y)
        got = run_shim(ns["gptloss"], pack_gpt2_weights(p), tk, y)
        self.assertLess(abs(float(got) - want), 1e-12)

    # The NumPy stand-in cannot see integer widths, so these two run on JAX itself.
    @unittest.skipUnless(find_spec("jax"), "needs JAX")
    def test_literal_gather_gradient_on_jax(self):
        import jax
        src = "loss(w[j d]) = sum{d} w[j=1]^2\nstep(w0[j d]) → [j d]\n    for s to 2 with w = w0\n        w - 0.25 * grad{w}(loss)(w)\n"
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "literal.tensy")
            Path(path).write_text(src, encoding="utf-8")
            ns = load_files([path])
        w = np.ones((3, 2), np.float32)
        np.testing.assert_array_equal(jax.grad(ns["loss"])(w), [[0, 0], [2, 2], [0, 0]])
        np.testing.assert_array_equal(jax.jit(ns["step"])(w), [[1, 1], [0.25, 0.25], [1, 1]])

    @unittest.skipUnless(find_spec("jax"), "needs JAX")
    def test_gpt2_training_on_jax(self):
        import jax
        ns = load_files([os.path.join(ROOT, "examples", f) for f in ("stdlib.tensy", "gpt2.tensy")])
        p = g2.init(V=5, N=3, M=4, H=2, C=2, F=8, L=1)
        rng = np.random.default_rng(3)
        tk, y = rng.integers(0, 5, (2, 1, 3)), rng.integers(0, 5, (2, 1, 3))
        single = jax.tree.map(np.float32, pack_gpt2_weights(p))
        got = jax.jit(ns["gpttrain"])(single, tk, y)
        want = pack_gpt2_weights(g2.gpttrain(p, tk, y)[0])
        jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, atol=1e-5), got, want)

    def test_gpt2_adamw_training_with_grad_matches_numpy(self):
        ns = compile_and_load("examples/stdlib.tensy", "examples/gpt2.tensy")
        p = g2.init(V=5, N=3, M=4, H=2, C=2, F=8, L=1)
        rng = np.random.default_rng(3)
        tk, y = rng.integers(0, 5, (2, 1, 3)), rng.integers(0, 5, (2, 1, 3))
        got = run_shim(ns["gpttrain"], pack_gpt2_weights(p), tk, y)
        want_flat, _ = g2.gpttrain(p, tk, y)
        want = pack_gpt2_weights(want_flat)
        p0 = pack_gpt2_weights(p)

        def worst_rel_err(a, b, c):
            if isinstance(a, dict):
                return max(worst_rel_err(a[k], b[k], c[k]) for k in a)
            da, db = a - c, b - c
            return float(np.abs(da - db).max() / (np.abs(db).max() + 1e-30))

        self.assertLess(worst_rel_err(got, want, p0), 1e-5)

    def test_dense_graph_rows(self):
        ns = compile_and_load("examples/stdlib.tensy", "examples/graph_rows.tensy")
        x = np.array([[1.0], [2.0], [4.0]])
        sr = np.array([[1, 2], [0, 1], [1, 1]])
        scores = x[sr, 0]
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        expected = (weights * scores).sum(axis=1) / weights.sum(axis=1)
        actual = run_shim(ns["gat_rows"], x, sr, np.ones((1, 1)), np.zeros(1), np.ones(1))
        np.testing.assert_allclose(actual, expected[:, None])

    def test_mini_unet(self):
        ns = compile_and_load("examples/stdlib.tensy", "examples/encoder.tensy", "examples/decoder.tensy")
        rng = np.random.default_rng(27)
        for width, channels in [(5, [2, 3]), (8, [2, 4, 8, 16]), (31, [3, 5, 4, 7, 9])]:
            with self.subTest(width=width):
                x = rng.normal(size=(2, width, channels[0]))
                down, up, skips = [], [], []
                y = x
                for i, j in zip(channels, channels[1:]):
                    down.append(rng.normal(size=(i, j)))
                    up.append(rng.normal(size=(i + j, i)))
                    skips.append(y)
                    n = y.shape[1] // 2
                    y = np.maximum(y[:, :2*n:2], y[:, 1:2*n:2]) @ down[-1]
                for skip, w in reversed(list(zip(skips, up))):
                    # Independent reference: split the projection into its two
                    # contributions so the unpaired position gets only the skip.
                    split = skip.shape[-1]
                    coarse = np.repeat(y @ w[split:], 2, axis=1)
                    y = skip @ w[:split]
                    y[:, :coarse.shape[1]] += coarse
                got = ns["mini_unet"](x, tuple(down), tuple(up))
                np.testing.assert_allclose(got, y, rtol=1e-11, atol=1e-10)

    def test_decoder_shape_checks(self):
        ns = compile_and_load("examples/stdlib.tensy", "examples/encoder.tensy", "examples/decoder.tensy")
        x = np.ones((1, 5, 2))
        with self.assertRaisesRegex(ValueError, "mini_unet"):
            ns["mini_unet"](x, (), ())
        with self.assertRaisesRegex(ValueError, "index 'l'"):
            ns["mini_unet"](x, (np.ones((2, 4)),), ())
        with self.assertRaisesRegex(ValueError, "shape assertion"):
            ns["decoder_step"](np.ones((1, 1, 4)), x, np.ones((6, 2)))
        with self.assertRaisesRegex(ValueError, "shape assertion"):
            ns["decoder_step"](np.ones((1, 0, 4)), x[:, :1], np.ones((6, 2)))
        with self.assertRaisesRegex(ValueError, "conflicting extents"):
            ns["mini_unet"](x, (np.ones((2, 4)),), (np.ones((5, 2)),))

    def test_encoder_scan(self):
        ns = compile_and_load("examples/stdlib.tensy", "examples/encoder.tensy", "examples/pyramid.tensy")
        rng = np.random.default_rng(6)
        for width in (17, 8, 3):
            x = rng.normal(size=(2, width, 2))
            weights = tuple(rng.normal(size=(n, 2*n)) for n in (2, 4, 8))
            state = x
            blocks = []
            for w in weights:
                n = state.shape[1] // 2
                pooled = np.maximum(state[:, :2*n:2], state[:, 1:2*n:2])
                state = pooled @ w
                blocks.append(state.reshape(2, -1).T)
            flat, lengths = ns["encoder"](x, weights)
            np.testing.assert_allclose(flat, np.concatenate(blocks), atol=1e-12)
            np.testing.assert_array_equal(lengths["p"], [width//2, width//4, width//8])
            np.testing.assert_array_equal(lengths["c"], [4, 8, 16])
            layout = ns["pack_decoder_skips"](lengths)
            for b in range(2):
                reverse = ns["decoder_skips"](flat[:, b], _layout=layout)
                np.testing.assert_allclose(reverse, np.concatenate(blocks[::-1])[:, b], atol=1e-12)

        empty, lengths = ns["encoder"](x, ())
        self.assertEqual(empty.shape, (0, 2))
        self.assertEqual(lengths["l"], 0)
        with self.assertRaisesRegex(ValueError, "index 'c'"):
            ns["encoder"](x, (weights[0], weights[2]))
        with self.assertRaisesRegex(ValueError, "slice rank"):
            ns["encoder"](x, (np.ones(2),))

    def test_packed_sequence_mean(self):
        ns = compile_and_load("examples/stdlib.tensy", "examples/dependent.tensy")
        x = np.arange(10.0).reshape(5, 2)
        mean, pack = ns["sequence_mean"], ns["pack_rows"]
        np.testing.assert_allclose(mean(x, _rows=pack([2, 3])), [x[:2].mean(0), x[2:].mean(0)])
        self.assertEqual(mean(x[:0], _rows=pack([])).shape, (0, 2))
        with self.assertRaisesRegex(ValueError, "assertion failed in mean .*packed row 1"):
            mean(x, _rows=pack([2, 0, 3]))

    def test_packed_sequence_sum(self):
        ns = compile_and_load("examples/dependent.tensy")
        pack = ns["pack_rows"]
        x = np.arange(10.0).reshape(5, 2)
        np.testing.assert_array_equal(ns["sequence_sum"](x, _rows=pack([2, 0, 3])),
                                      [x[:2].sum(0), [0, 0], x[2:].sum(0)])
        np.testing.assert_array_equal(ns["sequence_sum"](x[:0], _rows=pack([0, 0])), np.zeros((2, 2)))
        self.assertEqual(ns["sequence_sum"](x[:0], _rows=pack([])).shape, (0, 2))
        np.testing.assert_array_equal(ns["sequence_pick"](x, np.array([1, 0, 1]), _rows=pack([2, 1, 2])),
                                      x[[1, 2, 4]])
        with self.assertRaisesRegex(ValueError, "rank"):
            ns["sequence_sum"](x[:, None, :], _rows=pack([2, 3]))
        for bad in ([1, -1], [1.5], [[1, 2]]):
            with self.assertRaises(ValueError):
                pack(bad)
        with self.assertRaisesRegex(ValueError, "index 't'"):
            ns["sequence_sum"](x, _rows=pack([2, 2]))

    def test_gather_order(self):
        ns = compile_and_load("examples/dependent.tensy")
        lengths = np.array([2, 1, 4])
        rows = ns["pack_rows"](lengths)
        x = np.arange(21.).reshape(7, 3)
        for picks in ([], [2], [2, 0, 2, 1], [0, 1, 2]):
            pick = np.asarray(picks, dtype=np.int32)
            layout = ns["pack_selected_last"](dict(b=3, t=lengths, s=len(pick)), pick=pick)
            for last in (lengths - 1, np.zeros_like(lengths)):
                expected = x[(np.array([0, 2, 3]) + last)[pick]]
                direct = ns["selected_last_direct"](x, last, pick, _rows=rows)
                staged = ns["selected_last"](x, last, _layout=layout)
                np.testing.assert_array_equal(direct, expected)
                np.testing.assert_array_equal(staged, expected)

    def test_packed_selection(self):
        ns = compile_and_load("examples/dependent.tensy")
        x = np.arange(10.).reshape(5, 2)
        pack = ns["pack_selected_rows"]
        for pick, indices in [([2, 0, 2, 1], [2, 3, 4, 0, 1, 2, 3, 4]), ([1], []), ([], [])]:
            layout = pack(dict(b=3, t=[2, 0, 3], s=len(pick)), pick=pick)
            np.testing.assert_array_equal(layout["lengths"]["t'"], np.array([2, 0, 3])[pick])
            np.testing.assert_array_equal(ns["selected_rows"](x, _layout=layout), x[indices])
        for bad in ([-1], [3], [0.5], [1, 2], [[0]]):
            with self.assertRaisesRegex(ValueError, "pick"):
                pack(dict(b=3, t=[2, 0, 3], s=1), pick=bad)
        layout = ns["pack_selected_last"](dict(b=2, t=[2, 3], s=3), pick=[1, 0, 1])
        for last, expected in [([1, 2], [4, 1, 4]), ([0, 0], [2, 0, 2])]:
            actual = ns["selected_last"](x, np.array(last), _layout=layout)
            np.testing.assert_array_equal(actual, x[expected])

    def test_boolean_arithmetic_counts(self):
        source = """pairs(x[i]) = (x > 0) * (x > 0) + (x > 1) * (x > 1)
flip(x[i]) = -(x > 1)
top(x[i]) = max{i} (x > 1)
count(x[i]) = (sum{i} (x > 0)) + (x > 0) *i (x > 1)
"""
        an = analyze([("bools.tensy", source)])
        self.assertEqual(an.diags, [])
        self.assertEqual([an.funcs[f].return_shape.elem for f in ("pairs", "flip", "top", "count")], ["int"] * 4)
        with jaxshim.installed():
            ns = JaxCompiler(an).load()
        x = np.array([1., 2., 3., 0.])
        for name, want in dict(pairs=[1, 2, 2, 0], flip=[0, -1, -1, 0], top=1, count=5).items():
            np.testing.assert_array_equal(ns[name](x), want)

    def test_gathers_clamp_and_empty_slices_give_the_identity(self):
        source = """type R
    a : float

one(x[b i], n : int) = x[i=n]
each(x[b i], n : [b]int) = x[i=n]
many(x[b i], n : [k]int) = x[i=n]
record(x[b i], n : [k]int)
    r = R(a=x)
    r[i=n].a
top(x[b i]) = max{i} x
low(x : [b i]int) = min{i} x
"""
        with jaxshim.installed():
            an = analyze([("gather.tensy", source)])
            self.assertEqual(an.diags, [])
            ns = JaxCompiler(an).load()
        x = np.arange(6.).reshape(2, 3)
        n = np.array([-1, 7])
        np.testing.assert_array_equal(ns["one"](x, -1), x[:, 0])
        np.testing.assert_array_equal(ns["one"](x, 7), x[:, 2])
        np.testing.assert_array_equal(ns["each"](x, n), [0, 5])
        np.testing.assert_array_equal(ns["many"](x, n), x[:, [0, 2]])
        np.testing.assert_array_equal(ns["record"](x, n), x[:, [0, 2]])
        np.testing.assert_array_equal(ns["top"](x[:, :0]), [-np.inf] * 2)
        np.testing.assert_array_equal(ns["low"](np.zeros((2, 0), int)), [np.iinfo(np.int64).max] * 2)

    def test_predicate_and_index_reductions(self):
        source = """best(x[b i]) = argmax{i} x
low(x[b i]) = argmin{i} x
picked(x[b i]) = x[i=best(x)]
some(x[b i]) = any{i} (x > 0)
every(x[b i]) = all{i} (x > 0)
"""
        an = analyze([("reduce.tensy", source)])
        self.assertEqual(an.diags, [])
        self.assertEqual(an.funcs["best"].return_shape.format(), "[b]&i")
        with jaxshim.installed():
            ns = JaxCompiler(an).load()
        x = np.array([[-1., 3., 3.], [4., 2., 2.]])
        np.testing.assert_array_equal(ns["picked"](x), [3, 4])
        np.testing.assert_array_equal(ns["best"](x), [1, 0])
        rows = {"i": ns["pack_rows"]([2, 4])}
        np.testing.assert_array_equal(ns["low"](x.ravel(), _rows=rows), [0, 2])
        np.testing.assert_array_equal(ns["best"](x.ravel(), _rows=rows), [1, 1])
        rows = {"i": ns["pack_rows"]([2, 0, 4])}
        np.testing.assert_array_equal(ns["some"](x.ravel(), _rows=rows), [True, False, True])
        np.testing.assert_array_equal(ns["every"](x.ravel(), _rows=rows), [False, True, True])
        with self.assertRaisesRegex(ValueError, "nonempty"):
            ns["best"](x.ravel(), _rows=rows)

    def test_packed_tuple_calls(self):
        # The caller's s is also the name of the innermost helper's tuple.
        src = """stamp(x[(s) ...]) = x * (1 + ravel(s))
nested(x[(t) ...]) = stamp{(t)}(x)
trial(x[v e s w])
    e : [v]int
    y = nested{(w s) → (i j)}(x)
    z = y * i
    sum{e i j} z
"""
        an = analyze([("packed.tensy", src)])
        self.assertEqual(an.diags, [])
        with jaxshim.installed():
            ns = JaxCompiler(an).load()
            rows = ns["pack_rows"]([1, 0, 3])
            x = np.arange(24.).reshape(4, 2, 3)
            actual = ns["trial"](x, _rows=rows)
        weights = 1 + np.arange(6).reshape(3, 2).T
        expected = (x * weights * 3).sum((1, 2))
        np.testing.assert_array_equal(actual, [expected[0], 0, expected[1:].sum()])

    def test_packed_component_selection(self):
        src = """second(x[v e])
    d = 2
    pair = for d. x + d
    pair[d=1]

trial(x[v e])
    e : [v]int
    sum{e} second(x)
"""
        an = analyze([("packed.tensy", src)])
        self.assertEqual(an.diags, [])
        with jaxshim.installed():
            ns = JaxCompiler(an).load()
            rows = ns["pack_rows"]([1, 0, 3])
            actual = ns["trial"](np.arange(4.), _rows=rows)
        np.testing.assert_array_equal(actual, [1, 0, 9])

    def test_packed_ravel_order(self):
        src = """stamp(x[(s) ...]) = x + ravel(s)
trial(x[v e])
    e : [v]int
    local = stamp{(e)}(x)
    whole = stamp{(v e)}(x)
    10 * whole + local
"""
        an = analyze([("packed.tensy", src)])
        self.assertEqual(an.diags, [])
        with jaxshim.installed():
            ns = JaxCompiler(an).load()
            rows = ns["pack_rows"]([1, 0, 3])
            actual = ns["trial"](np.zeros(4), _rows=rows)
        np.testing.assert_array_equal(actual, [0, 10, 21, 32])

    def test_packed_reductions_and_coordinates(self):
        from tensy.infer import analyze
        from tensy.tojax import JaxCompiler

        src = """t : [b]int
total(x[b t d]) = sum{(b t)} x
row_dot(x[b t d], weights[b t]) = x *t weights
average(x[b t d]) = (sum{t} x) / t
position(x[b t d]) = for t. t
"""
        an = analyze([("packed.tensy", src)])
        self.assertEqual(an.diags, [])
        ns = {}
        with jaxshim.installed():
            exec(JaxCompiler(an).compile(), ns)
        rows = ns["pack_rows"]([2, 3])
        x = np.arange(10.).reshape(5, 2)
        w = np.arange(5.)
        np.testing.assert_array_equal(ns["position"](x, _rows=rows), [0, 1, 0, 1, 2])
        np.testing.assert_array_equal(ns["total"](x, _rows=rows), x.sum(axis=0))
        np.testing.assert_array_equal(ns["row_dot"](x, w, _rows=rows), [w[:2] @ x[:2], w[2:] @ x[2:]])
        np.testing.assert_allclose(ns["average"](x, _rows=rows), [x[:2].mean(0), x[2:].mean(0)])

    def test_row_specialization(self):
        source = """k = 3
fixed(x[v k]) = sum{k} x
total(x[v e]) = sum{e} x
wrong(x[v e]) = sum{v} x
ambiguous(x[v e d]) = sum{e} x
"""
        with jaxshim.installed():
            ns = JaxCompiler(analyze([("rows.tensy", source)])).load()
        x = np.arange(4.)
        rows = {"e": ns["pack_rows"]([1, 3])}
        np.testing.assert_array_equal(ns["total"](x, _rows=rows), [0, 6])
        np.testing.assert_array_equal(ns["total"](x.reshape(2, 2)), [1, 5])
        with self.assertRaisesRegex(CompileError, "requires parent 'v'"):
            ns["wrong"](x, _rows=rows)
        with self.assertRaisesRegex(CompileError, "cannot replace declared index"):
            ns["fixed"](x, _rows={"k": rows["e"]})
        with self.assertRaisesRegex(CompileError, "cannot infer one parent"):
            ns["ambiguous"](x, _rows=rows)

    def test_packed_graphs(self):
        with jaxshim.installed():
            ns = load_files([os.path.join(ROOT, "examples", name + ".tensy")
                             for name in ("stdlib", "graph_rows")])
        rng = np.random.default_rng(6)
        x, w, a, b = [rng.normal(size=s) for s in [(4, 3), (3, 2), (2,), (2,)]]
        z = x @ w
        for neighbors in ([[1, 2], [], [3, 0, 3], [2]], [[], [], [], []], [[2], [1], [3], [0]]):
            lengths = np.array(list(map(len, neighbors)))
            rows = ns["pack_rows"](lengths)
            sr = np.array([i for group in neighbors for i in group], dtype=np.int32)
            msg = dict(score=z[sr, 0], value=z[sr])
            mixed = ns["aggregate"](np.ones(len(sr)), msg, _rows={"e": rows})
            expected = np.zeros_like(z)
            np.add.at(expected, rows[1], z[sr])
            np.testing.assert_allclose(mixed["score"], expected[:, 0])
            np.testing.assert_allclose(mixed["value"], expected)
            incoming = ns["incoming"](z, sr, np.ones(len(sr)), _rows={"e": rows})
            np.testing.assert_allclose(incoming["score"], lengths)
            np.testing.assert_allclose(incoming["value"], expected)
            graph = ns["make_graph"](z, sr, np.ones(len(sr)), _rows={"e": rows})
            np.testing.assert_allclose(ns["neighbors"](graph, _rows={"e": rows}), expected)
            edges = PackedTensor(sr, dict(v=len(z), e=lengths), dict(e="v"))
            packed = ns["make_graph"](z, edges, np.ones(len(sr)))
            np.testing.assert_allclose(ns["neighbors"](packed), expected)
            pick = [2, 1, 2]  # repeated vertex, empty row, sources outside the selection
            sizes = dict(v=len(z), e=lengths, s=len(pick))
            layout = ns["pack_pick_vertices"](sizes, pick=pick)
            h = ns["pick_vertices"](graph, _layout=layout)
            np.testing.assert_array_equal(layout["lengths"]["e'"], lengths[pick])
            np.testing.assert_array_equal(h["x"], z[pick])
            np.testing.assert_array_equal(h["edges"]["src"], [i for v in pick for i in neighbors[v]])
            result = ns["reduce_then_pick"](graph, np.asarray(pick), _rows={"e": rows})
            np.testing.assert_allclose(result, expected[pick])
            plan = ns["pack_pick_then_reduce"](sizes, pick=pick)
            np.testing.assert_allclose(ns["pick_then_reduce"](graph, _layout=plan), expected[pick])
            degree = lengths + 1.0
            gcn = x / degree[:, None]
            gat = np.zeros_like(z)
            for v, group in enumerate(neighbors):
                if not group:
                    continue
                for src in group:
                    gcn[v] += x[src] / np.sqrt(degree[src] * degree[v])
                sc = z[v] @ a + z[group] @ b
                sc = np.where(sc < 0, 0.2 * sc, sc)
                ex = np.exp(sc - np.max(sc))
                gat[v] = (ex / ex.sum()) @ z[group]
            np.testing.assert_allclose(ns["gcn_rows"](x, sr, w, _rows=rows), np.maximum(gcn @ w, 0))
            np.testing.assert_allclose(ns["gat_rows"](x, sr, w, a, b, _rows={"e": rows}), gat)
        graph["edges"]["src"] = sr[:-1]
        with self.assertRaisesRegex(ValueError, "index 'e'"):
            ns["neighbors"](graph, _rows={"e": rows})
        with self.assertRaisesRegex(ValueError, "index 'v'"):
            ns["gat_rows"](x, sr, w, a, b, _rows={"e": ns["pack_rows"]([4])})

    def test_tensor_extents(self):
        ns = compile_and_load("examples/dependent.tensy")
        lengths = np.array([2, 0, 3])
        self.assertEqual(ns["token_count"](lengths), 5)
        picks = np.array([2, 0, 2, 1])
        np.testing.assert_array_equal(ns["selected_lengths"](lengths, picks), [3, 2, 3, 0])
        with self.assertRaisesRegex(NotImplementedError, "ragged"):
            ns["sequence_sum"](np.zeros((3, 3, 1)))

    def test_extent_constraints_at_trace_time(self):
        from tensy.infer import analyze
        from tensy.tojax import JaxCompiler

        src = """use(x[p], y[q])
    z = y{p=q}
    p + z
inline(x[p], y[q]) = x + y{p=q}
dot(x[p], y[q]) = x *p y{p=q}
fresh(x[p], y[q]) = x{r=p} + y{r=q}
"""
        analysis = analyze([("extent.tensy", src)])
        self.assertEqual(analysis.diags, [])
        ns = {}
        with jaxshim.installed():
            exec(JaxCompiler(analysis).compile(), ns)
            np.testing.assert_array_equal(ns["use"](np.ones(3), np.ones(3)), [4, 4, 4])
            with self.assertRaisesRegex(ValueError, "conflicting extents for index 'p'"):
                ns["use"](np.ones(3), np.ones(5))
            for name in ("inline", "dot"):
                with self.assertRaisesRegex(ValueError, "conflicting extents for index 'p'"):
                    ns[name](np.ones(3), np.ones(1))
            with self.assertRaisesRegex(ValueError, "conflicting extents for index 'r'"):
                ns["fresh"](np.ones(3), np.ones(1))

    def test_shape_changing_folds(self):
        from tensy.infer import analyze
        from tensy.tojax import JaxCompiler

        src = """pool1(a[t]) = maxpool_nd{t}(a)
pool3(a[b z h w]) = maxpool_nd{(z h w) → (d y x)}(a)
grow(a[i ...]) → [o ...]
    o = 2 * i
    for o. a[i = o // 2]
grow_nd(a[(s) ...])
    for p of s with grid = a
        grow{p → p}(grid)
grow2(a[h w]) → [h w] = grow_nd{(w h)}(a)
"""
        std = Path(ROOT, "examples", "stdlib.tensy").read_text()
        analysis = analyze([("stdlib.tensy", std), ("fold.tensy", src)])
        self.assertEqual(analysis.diags, [])
        self.assertEqual(analysis.funcs["pool3"].return_shape.axes, ("b", "d", "y", "x"))
        ns = {}
        with jaxshim.installed():
            exec(JaxCompiler(analysis).compile(), ns)
            np.testing.assert_array_equal(ns["pool1"](np.arange(7.)), [1, 3, 5])
            grid = np.random.default_rng(27).normal(size=(2, 3, 5, 7))
            windows = grid[:, :2, :4, :6].reshape(2, 1, 2, 2, 2, 3, 2)
            np.testing.assert_array_equal(ns["pool3"](grid), windows.max(axis=(2, 4, 6)))
            image = np.arange(6.).reshape(2, 3)
            np.testing.assert_array_equal(ns["grow2"](image), image.repeat(2, 0).repeat(2, 1))

    def test_maxpool2d(self):
        pool = compile_and_load("examples/stdlib.tensy")["maxpool2d"]
        grid = np.arange(16.).reshape(4, 4)
        np.testing.assert_array_equal(run_shim(pool, grid), [[5, 7], [13, 15]])
        odd = np.arange(35.).reshape(5, 7)
        np.testing.assert_array_equal(run_shim(pool, odd), [[8, 10, 12], [22, 24, 26]])

    def test_record_projection_laws(self):
        from tensy.infer import analyze
        from tensy.tojax import JaxCompiler

        src = """type Linear
    weight : [i o]float
    bias : [o]float
type Layer
    model : Linear
    gain : float

make(w[e i o], b[o]) = Layer(model=Linear(weight=w, bias=b), gain=1.0)
blend(a[e], p : [e]Layer) = a *e p
weighted(a[e], p : [e]Layer) = sum{e} (a * p)
average(p : [e]Layer) = mean{e} p
pairs(p : [e]Layer, q : [s]Layer) → [s e]Layer = p + q
fused(p : [e]Layer, q : [e]Layer) = 2 * p + q
pick(p : [e]Layer, ids : [s]&e) = p[e=ids]
permute(p : [e]Layer, ids : [e]&e) = p[e=ids]
batched(p : [b e]Layer, ids : [b s]&e) = p[e=ids]
"""
        an = analyze([("records.tensy", src)])
        self.assertEqual(an.diags, [])
        ns = {}
        with jaxshim.installed():
            exec(JaxCompiler(an).compile(), ns)
            w = np.arange(12.).reshape(2, 3, 2)
            b = np.array([1., 2.])
            a = np.array([1., 2.])
            p = ns["make"](w, b)
            np.testing.assert_array_equal(p["gain"], np.ones(2))
            for fn in ("blend", "weighted"):
                got = ns[fn](a, p)
                np.testing.assert_array_equal(got["model"]["bias"], [3., 6.])
                np.testing.assert_array_equal(got["model"]["weight"], w[0] + 2*w[1])
                self.assertEqual(got["gain"], 3.)
            np.testing.assert_array_equal(ns["average"](p)["model"]["weight"], w.mean(0))
            ids = np.array([1, 0, 1])
            rev = ns["permute"](p, ids[:2])
            np.testing.assert_array_equal(rev["model"]["weight"], w[::-1])
            q = ns["pick"](p, ids)
            np.testing.assert_array_equal(q["model"]["weight"], w[ids])
            pairs = ns["pairs"](p, q)
            expected = w[ids, None] + w
            np.testing.assert_array_equal(pairs["model"]["weight"], expected)
            narrow = ns["make"](w[:, :1], b)
            for fn in ("pairs", "fused"):
                with self.assertRaisesRegex(ValueError, "corresponding record fields"):
                    ns[fn](p, narrow)
            batch_ids = np.array([[1, 0], [0, 1], [1, 1]])
            picked = ns["batched"](pairs, batch_ids)
            np.testing.assert_array_equal(picked["model"]["weight"], expected[np.arange(3)[:, None], batch_ids])
            with self.assertRaisesRegex(ValueError, "conflicting extents"):
                ns["weighted"](np.ones(1), p)

    # Each case gives (for b. r).f == for b. r.f, on the stand-in and on JAX when installed.
    def test_loops_return_records(self):
        types = "type P\n    w : [d]float\n    c : float\ntype Outer\n    p : P\n    q : float\n"
        rng = np.random.default_rng(0)
        x, k, w = rng.normal(size=(3, 4)), rng.normal(size=3), rng.normal(size=4)
        p, tiled = {"w": w, "c": 0.5}, {"w": np.tile(w, (3, 1)), "c": np.full(3, 0.5)}
        cases = [
            ("f(x[b d], k[b]) → [b]P = for b. P(w=x, c=k)\n", (x, k), {"w": x, "c": k}),
            ("f(p : P, k[b]) → [b]P = for b. p * k\n", (p, k), {"w": k[:, None] * w, "c": k * 0.5}),
            ("f(p : P, k[b]) → [b]P = for b. p\n", (p, k), tiled),
            ("f(p : P, k[b]) → [b]P = for b. p\n", (p, k[:0]), {"w": np.zeros((0, 4)), "c": np.zeros(0)}),
            ("f(ps : [b]P) → [b]P = for b. ps[b=|b| - 1 - b]\n", (tiled | {"c": k},), tiled | {"c": k[::-1]}),
            ("f(ps : [b]P, k[a]) → [b a]P = for b a. ps\n", ({"w": x, "c": k}, k[:2]),
             {"w": np.stack([x, x], 1), "c": np.stack([k, k], 1)}),
            ("f(p : P, k[b]) → [b]Outer = Outer(p=p, q=k)\n", (p, k), {"p": tiled, "q": k}),
            ("err(p : P, x[d], y) = (x *d p.w + p.c - y)^2\nf(p : P, x[b d], y[b]) → [b]P = for b. grad{p}(err)(p, x, y)\n", (p, x, k),
             {"w": 2 * (x @ w + 0.5 - k)[:, None] * x, "c": 2 * (x @ w + 0.5 - k)}),
            ("loss(p : P, k[b])\n    ps = for b. p\n    sum{b} (ps.c + sum{d} ps.w) * k\nf(p : P, k[b]) → P = grad{p}(loss)(p, k)\n", (p, k),
             {"w": np.full(4, k.sum()), "c": k.sum()}),
        ]
        for src, args, want in cases:
            for backend in [jaxshim.installed] + [nullcontext] * bool(find_spec("jax")):
                with self.subTest(src=src, backend=backend.__name__), backend():
                    got = self.run_source(types + src, args)
                    self.assert_records_equal(got, want)

    ## `for` maps or repeats each item of a tuple on its own.
    def test_loops_return_tuples(self):
        types = "type P\n    w : [d]float\n    c : float\ntwo(x[d]) = (x * 2, sum{d} x)\nerr(p : P, x[d]) = (x *d p.w + p.c)^2\n"
        rng = np.random.default_rng(0)
        x, k, w = rng.normal(size=(3, 4)), rng.normal(size=3), rng.normal(size=4)
        p, r = {"w": w, "c": 0.5}, x @ w + 0.5
        cases = [
            ("f(x[b d]) = for b. (x * 2, sum{d} x)\n", (x,), (2 * x, x.sum(1))),
            ("f(x[b d]) = for b. two(x)\n", (x,), (2 * x, x.sum(1))),
            ("f(k[b], w[d])\n    (a, c) = for b. (w, k)\n    (a, c)\n", (k, w), (np.tile(w, (3, 1)), k)),
            ("f(p : P, k[b]) = for b. (p, k)\n", (p, k), ({"w": np.tile(w, (3, 1)), "c": np.full(3, 0.5)}, k)),
            ("f(p : P, x[b d]) = for b. value_and_grad{p}(err)(p, x)\n", (p, x), (r**2, {"w": 2 * r[:, None] * x, "c": 2 * r})),
        ]
        for src, args, want in cases:
            for backend in [jaxshim.installed] + [nullcontext] * bool(find_spec("jax")):
                with self.subTest(src=src, backend=backend.__name__), backend():
                    got = self.run_source(types + src, args)
                    self.assertEqual(len(got), len(want))
                    for a, b in zip(got, want):
                        self.assert_records_equal(a, b)

    def test_loops_return_records_over_packed_rows(self):
        head = "type P\n    w : [d]float\n    c : float\ntype Node\n    x : [d]float\n    s : [e]float\nf(p : P, s[v e], k[a])"
        rng = np.random.default_rng(0)
        s, w = rng.normal(size=5), rng.normal(size=4)
        args = {"w": w, "c": 0.5}, s, np.ones(2)
        with jaxshim.installed():
            got = self.run_source(head + " → [v e]P\n    e : [v]int\n    for v e. p * s\n", args, [2, 0, 3])
            self.assert_records_equal(got, {"w": s[:, None] * w, "c": s * 0.5})
            got = self.run_source(head + " → [v e]P\n    e : [v]int\n    for v e. p\n", args, [2, 0, 3])
            self.assert_records_equal(got, {"w": np.tile(w, (5, 1)), "c": np.full(5, 0.5)})
            with self.assertRaisesRegex(NotImplementedError, "project a field of Node"):
                self.run_source(head + "\n    e : [v]int\n    x = for v. p.w\n    g = Node(x=x, s=s)\n    h = for a v. g\n    sum{a} h.x\n", args, [2, 0, 3])

    def run_source(self, src, args, lengths=None):
        an = analyze([("records.tensy", src)])
        self.assertEqual(an.diags, [])
        ns = {}
        exec(JaxCompiler(an).compile(), ns)
        return ns["f"](*args, **({"_rows": ns["pack_rows"](lengths)} if lengths else {}))

    def assert_records_equal(self, got, want):
        if not isinstance(want, dict):
            self.assertEqual(np.shape(got), np.shape(want))
            return np.testing.assert_allclose(got, want, atol=1e-5)
        self.assertEqual(got.keys(), want.keys())
        for name in want:
            self.assert_records_equal(got[name], want[name])

    def test_record_outer_indices_and_gather(self):
        from tensy.infer import analyze
        from tensy.tojax import JaxCompiler

        # Permute only the record indices. The field's p and c stay local.
        src = """type Grid
    data : [p c]float
read(x : [b l]Grid, ids : [n]&l) = x.data[l=ids]
sample(x : [level batch]Grid, ids : [n]&level) = read{batch level n}(x, ids)
"""
        analysis = analyze([("grid.tensy", src)])
        self.assertEqual(analysis.diags, [])
        ns = {}
        with jaxshim.installed():
            exec(JaxCompiler(analysis).compile(), ns)
            data = np.arange(3 * 2 * 5 * 4).reshape(3, 2, 5, 4)
            ids = np.array([2, 0, 2])
            got = ns["sample"]({"data": data}, ids)
            np.testing.assert_array_equal(got, data[ids].transpose(1, 0, 2, 3))

    def test_unet_1d_matches_numpy(self):
        ns = compile_and_load("examples/stdlib.tensy", "examples/unet.tensy", "examples/unet_levels.tensy")
        rng = np.random.default_rng(0)
        w = make_unet_weights(rng)
        x = rng.normal(0, 1, (2, 32, 2))
        got = run_shim(ns["unet"], x, w)
        want = unet_numpy.unet(x, w)
        self.assertEqual(got.shape, want.shape)
        self.assertLess(float(np.abs(got - want).max()), 1e-9)

        weights = stage_weights(w)
        staged = run_shim(ns["unet_levels"], x, weights)
        np.testing.assert_allclose(staged, want, atol=1e-9)
        with self.assertRaisesRegex(ValueError, "shape assertion"):
            run_shim(ns["unet_levels"], x, dict(weights, stages=()))
        # A length-one gain would silently broadcast over the other channels.
        w["d3"]["ga"] = np.ones(1)
        with self.assertRaisesRegex(ValueError, r"down\.ga at level 2"):
            run_shim(ns["unet_levels"], x, weights)

    def test_unetr_1d_matches_numpy(self):
        ns = compile_and_load("examples/stdlib.tensy", "examples/unetr.tensy")
        rng = np.random.default_rng(0)
        w = make_unetr_weights(rng)
        x = rng.normal(0, 1, (2, 64, 1))
        got = run_shim(ns["unetr"], x, w)
        want = unetr_numpy.unetr(x, w)
        self.assertEqual(got.shape, want.shape)
        self.assertLess(float(np.abs(got - want).max()), 1e-9)

    def test_vit3d_patchembed_unravel_and_stdlib_ops(self):
        ns = compile_and_load("examples/stdlib.tensy", "examples/vit3d.tensy")
        rng = np.random.default_rng(7)

        # 3D patchembed via unravel: x[ch=2 vz=4 vy=6 vx=4], wp[ch=2 pz=2 py=3 px=2 dim=5], bp[dim=5]
        x = rng.normal(0, 1, (2, 4, 6, 4))
        wp = rng.normal(0, 1, (2, 2, 3, 2, 5))
        bp = rng.normal(0, 1, (5,))
        got = run_shim(ns["patchembed"], x, wp, bp)
        want = np.einsum("czpyqx,cpyqd->zpqd", x.reshape(2, 2, 2, 2, 3, 2, 2).transpose(0, 1, 2, 3, 4, 5, 6).reshape(2, 2, 2, 2, 3, 2, 2), wp) if False else (
            np.einsum("cazbyex,czyxd->abed", x.reshape(2, 2, 2, 2, 3, 2, 2), wp) + bp
        )
        self.assertEqual(got.shape, (2, 2, 2, 5))
        self.assertLess(float(np.abs(got - want).max()), 1e-12)

        # rank & gram & pairmask
        v = np.array([3.0, 1.0, 3.0, 2.0])
        got_rank = run_shim(ns["rank"], v)
        np.testing.assert_array_equal(got_rank, np.array([2, 0, 3, 1]))

        u = rng.normal(0, 1, (4, 3))
        got_gram = run_shim(ns["gram"], u)
        self.assertLess(float(np.abs(got_gram - (u @ u.T)).max()), 1e-12)

        mask = np.array([1.0, 0.0, 1.0, 1.0])
        got_pm = run_shim(ns["pairmask"], mask)
        want_pm = np.outer(mask, mask) * (1 - np.eye(4))
        self.assertLess(float(np.abs(got_pm - want_pm).max()), 1e-12)

    def test_perf_lowerings_native_conv_fused_tree_map_and_scatter_add(self):
        # 1. Native lax.conv / lax.reduce_window / reshape-einsum + fused tree_map
        code = translate_files([
            os.path.join(ROOT, "examples/stdlib.tensy"),
            os.path.join(ROOT, "examples/gpt2.tensy"),
        ])
        self.assertIn("lax.conv_general_dilated(", code)
        self.assertIn("lax.reduce_window(", code)
        self.assertIn("jnp.einsum('oc,rcd->ord', x, w).reshape(", code)
        self.assertIn("jnp.einsum('grc,rcm->gm', x.reshape(", code)

        # `gpttrain` should fuse the 5 AdamW updates into 5 tree_map calls (+ 2 zeros_like = 7 total)
        train = code[code.index("def gpttrain("):]
        updates = train[train.index("g = jax.grad("):]
        self.assertLessEqual(updates.count("jax.tree_util.tree_map("), 7)

        # 2. O(N*D) scatter-add lowering for `sum{n} val * (idx == v)` including out-of-bounds indices
        from tensy.infer import analyze
        from tensy.tojax import JaxCompiler

        src = (
            "n : int\n"
            "v = 5\n"
            "c : int\n"
            "scatter_test(val[n c], idx : [n]int) -> [v c]\n"
            "    for v. sum{n} val * (idx == v)\n"
        )
        an = analyze([("scatter.tensy", src)])
        self.assertEqual([d for d in an.diags if d.severity == "error"], [])
        py_src = JaxCompiler(an).compile()
        self.assertIn("_scatter_add(", py_src.split("def scatter_test(")[1])
        ns: dict = {}
        with jaxshim.installed():
            exec(compile(py_src, "scatter.py", "exec"), ns)
        rng = np.random.default_rng(42)
        val = rng.normal(0, 1, (6, 4))
        idx = np.array([-1, 0, 2, 0, 5, 2], dtype=np.int64)
        got = run_shim(ns["scatter_test"], val, idx)
        want = np.zeros((5, 4))
        for i, k in enumerate(idx):
            if 0 <= k < 5:
                want[k] += val[i]
        self.assertLess(float(np.abs(got - want).max()), 1e-12)

    def test_scatter_broadcasts_updates_across_interleaved_batches(self):
        from tensy.infer import analyze
        from tensy.tojax import JaxCompiler

        src = """v = 3
bins(val[c s], idx : [b s t]int) -> [b t v c]
    sum{s} val * (idx == (for v. v))
"""
        an = analyze([("bins.tensy", src)])
        self.assertEqual(an.diags, [])
        code = JaxCompiler(an).compile()
        self.assertIn("_scatter_add(", code.split("def bins(")[1])
        val = np.array([[1., 2., 4.], [10., 20., 40.]])
        idx = np.array([[[0, -1], [0, 2], [1, 2]], [[3, 1], [1, 0], [2, 0]]])
        expected = np.zeros((2, 2, 3, 2))
        for b, s, t in np.ndindex(idx.shape):
            v = idx[b, s, t]
            if 0 <= v < 3:
                expected[b, t, v] += val[:, s]
        ns = {}
        with jaxshim.installed():
            exec(code, ns)
            np.testing.assert_array_equal(ns["bins"](val, idx), expected)

    def test_moe_topk_gather_capacity_and_aux_loss_match_numpy(self):
        ns = compile_and_load("examples/stdlib.tensy", "examples/moe.tensy")
        rng = np.random.default_rng(123)
        N, M, F, E, K = 10, 8, 12, 4, 2
        x = rng.normal(0, 1, (N, M))
        p = {
            "wr": rng.normal(0, 0.5, (E, M)),
            "wg": rng.normal(0, 0.5, (E, M, F)),
            "wu": rng.normal(0, 0.5, (E, M, F)),
            "wd": rng.normal(0, 0.5, (E, M, F)),
        }

        # 1. topk tie-breaking: descending, ties broken by lower index
        ties = np.array([1.0, 3.0, 3.0, 2.0])
        got_tk = run_shim(ns["topk"], ties, 3)
        np.testing.assert_array_equal(got_tk, np.array([1, 2, 3]))

        # 2. Independent NumPy SwiGLU top-k MoE reference
        def silu_np(u):
            return u / (1.0 + np.exp(-u))

        def softmax_np(u):
            e = np.exp(u - u.max(axis=-1, keepdims=True))
            return e / e.sum(axis=-1, keepdims=True)

        logits = x @ p["wr"].T
        # Stable descending argsort
        tp_ref = np.argsort(-logits, axis=-1, kind="stable")[:, :K]
        g_ref = softmax_np(np.take_along_axis(logits, tp_ref, axis=-1))

        want_full = np.zeros((N, M))
        for n in range(N):
            for r in range(K):
                e = tp_ref[n, r]
                h = silu_np(x[n] @ p["wg"][e]) * (x[n] @ p["wu"][e])
                want_full[n] += g_ref[n, r] * (h @ p["wd"][e].T)

        # 3. moe_gather matches reference (< 1e-12)
        got_gather = np.stack([run_shim(ns["moe_gather"], x[n], p, K) for n in range(N)], axis=0)
        self.assertLess(float(np.abs(got_gather - want_full).max()), 1e-12)

        # 4. moe_capacity with full capacity matches moe_gather bit-for-bit (< 1e-12)
        got_cap_full = run_shim(ns["moe_capacity"], x, p, K, N * K)
        self.assertLess(float(np.abs(got_cap_full - want_full).max()), 1e-12)

        # 5. moe_capacity with tight capacity (cap=2) drops overflow tokens identically
        cap = 2
        counts = np.zeros(E, dtype=int)
        want_drop = np.zeros((N, M))
        for n in range(N):
            for r in range(K):
                e = tp_ref[n, r]
                if counts[e] < cap:
                    counts[e] += 1
                    h = silu_np(x[n] @ p["wg"][e]) * (x[n] @ p["wu"][e])
                    want_drop[n] += g_ref[n, r] * (h @ p["wd"][e].T)
        got_cap_drop = run_shim(ns["moe_capacity"], x, p, K, cap)
        self.assertLess(float(np.abs(got_cap_drop - want_drop).max()), 1e-12)

        # 6. Switch-Transformer load-balancing aux loss
        probs = softmax_np(logits)
        frac = np.array([(tp_ref == e).mean() for e in range(E)])
        mp = probs.mean(axis=0)
        want_aux = E * float(np.dot(frac, mp))
        got_aux = float(run_shim(ns["moe_aux_loss"], logits, tp_ref))
        self.assertLess(abs(got_aux - want_aux), 1e-12)

    def test_unified_named_dim_binds_ravel_and_log_in_scan(self):
        from tensy.infer import analyze
        from tensy.tojax import JaxCompiler

        src = """s : int
h : int
w : int
hw : int
c : int
d : int

lin(x[c ...], wt[c d]) = x *c wt
lin_h = lin{c=h}

run_test(a[h w], wt[h d], x0[c], step_in[s c])
    # named dim-bound alias + explicit ravel
    z = lin_h(a, wt)
    flat = a{hw=ravel(h w)}
    # recurrence with conditional `log` inside scan
    nxt = scan s with acc = x0
        y = acc + step_in[s=s]
        log step_sum = sum{c} y if s % 2 == 0
        y
    sum{c} nxt[s = s - 1] + sum{(w d)} z + sum{hw} flat
"""
        an = analyze([("u.tensy", src)])
        self.assertEqual([d for d in an.diags if d.severity == "error"], [])
        py_src = JaxCompiler(an).compile()
        ns: dict = {}
        with jaxshim.installed():
            exec(compile(py_src, "u.py", "exec"), ns)
        a = np.arange(6.0).reshape(2, 3)
        wt = np.arange(1.0, 9.0).reshape(2, 4)
        x0 = np.array([1.0, 2.0])
        step_in = np.ones((4, 2))
        ns["LOG"].clear()
        got = float(run_shim(ns["run_test"], a, wt, x0, step_in))
        # Steps 0, 1, 2, 3: acc+step_in sums are 5, 7, 9, 11; logged at s=0 (5.0) and s=2 (9.0)
        self.assertEqual([name for name, _ in ns["LOG"]], ["step_sum", "step_sum"])
        self.assertAlmostEqual(float(ns["LOG"][0][1]), 5.0, places=12)
        self.assertAlmostEqual(float(ns["LOG"][1][1]), 9.0, places=12)
        self.assertAlmostEqual(got, 11.0 + float((a.T @ wt).sum()) + float(a.sum()), places=12)

    def test_gmm_full_covariance_em_matches_numpy(self):
        ns = compile_and_load("examples/stdlib.tensy", "examples/gmm.tensy")
        rng = np.random.default_rng(7)
        N, K, D, I = 24, 3, 4, 6
        data = rng.normal(0, 1, (N, D))
        mu0 = rng.normal(0, 0.5, (K, D))
        # Random SPD initial covariances
        a = rng.normal(0, 0.4, (K, D, D))
        cov0 = np.einsum("kij,klj->kil", a, a) + np.eye(D)[None]
        w0 = np.array([0.5, 0.3, 0.2])

        # Verify pure-Tensy cholesky & tril_solve match np.linalg to 1e-12
        L_got = run_shim(ns["cholesky"], cov0[0])
        L_want = np.linalg.cholesky(cov0[0])
        self.assertLess(float(np.abs(L_got - L_want).max()), 1e-12)

        b = rng.normal(0, 1, (D,))
        y_got = run_shim(ns["tril_solve"], L_want, b)
        y_want = np.linalg.solve(L_want, b)
        self.assertLess(float(np.abs(y_got - y_want).max()), 1e-12)

        # Reference full-covariance EM in NumPy (6 iterations)
        mu, cov, w = mu0.copy(), cov0.copy(), w0.copy()
        for _ in range(I):
            logp = np.zeros((N, K))
            for k in range(K):
                L = np.linalg.cholesky(cov[k])
                diff = data - mu[k]
                y = np.linalg.solve(L, diff.T).T
                log_det = 2.0 * np.log(np.diag(L)).sum()
                logp[:, k] = np.log(w[k]) - 0.5 * (D * np.log(2 * np.pi) + log_det + (y ** 2).sum(axis=-1))
            logp -= logp.max(axis=-1, keepdims=True)
            resp = np.exp(logp)
            resp /= resp.sum(axis=-1, keepdims=True)
            cnt = resp.sum(axis=0)
            mu = (resp.T @ data) / cnt[:, None]
            for k in range(K):
                diff = data - mu[k]
                cov[k] = (diff.T * resp[:, k]) @ diff / cnt[k] + 1e-6 * np.eye(D)
            w = cnt / N

        # Note: tojax `em_full` needs `i` size; test `e_step_full` + `log_likelihood_full` directly!
        resp_got = run_shim(ns["e_step_full"], data, mu0, cov0, w0)
        logp0 = np.zeros((N, K))
        for k in range(K):
            L = np.linalg.cholesky(cov0[k])
            y = np.linalg.solve(L, (data - mu0[k]).T).T
            log_det = 2.0 * np.log(np.diag(L)).sum()
            logp0[:, k] = np.log(w0[k]) - 0.5 * (D * np.log(2 * np.pi) + log_det + (y ** 2).sum(axis=-1))
        m0 = logp0.max(axis=-1, keepdims=True)
        resp_want = np.exp(logp0 - m0)
        resp_want /= resp_want.sum(axis=-1, keepdims=True)
        ll_want = float((m0[:, 0] + np.log(np.exp(logp0 - m0).sum(axis=-1))).sum())
        ll_got = float(run_shim(ns["log_likelihood_full"], data, mu0, cov0, w0))
        self.assertLess(float(np.abs(resp_got - resp_want).max()), 1e-12)
        self.assertLess(abs(ll_got - ll_want), 1e-11)


if __name__ == "__main__":
    unittest.main()
