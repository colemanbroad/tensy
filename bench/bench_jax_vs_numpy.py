"""Benchmark Tensy->JAX vs hand-written native JAX vs independent NumPy mirrors.

Run with:
    just bench
    # or: uv run --python 3.12 --with jax python bench/bench_jax_vs_numpy.py
"""

from __future__ import annotations

import os
import sys
import time
import warnings

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
BENCH_REF = os.path.join(ROOT, "bench", "ref")
sys.path.insert(0, BENCH_REF)

import gpt2_numpy as g2  # noqa: E402
import unet_numpy  # noqa: E402
import unetr_numpy  # noqa: E402

from bench import native_jax  # noqa: E402
from tensy.ad import expand_grads  # noqa: E402
from tensy.infer import analyze  # noqa: E402
from tensy.tojax import JaxCompiler, translate_files  # noqa: E402
from tests.test_tojax import (  # noqa: E402
    make_unet_weights,
    make_unetr_weights,
    pack_gpt2_weights,
)


def compile_real_jax(*rel_paths: str) -> dict:
    paths = [os.path.join(ROOT, p) for p in rel_paths]
    src = translate_files(paths)
    ns: dict = {}
    exec(compile(src, rel_paths[-1] + ".py", "exec"), ns)
    return ns


def compile_real_jax_src_ad(*rel_paths: str) -> dict:
    files = [(p, open(os.path.join(ROOT, p)).read()) for p in rel_paths]
    expanded = expand_grads(files)
    an = analyze(expanded)
    src = JaxCompiler(an).compile()
    assert "jax.grad" not in src, "src->src AD emitted jax.grad!"
    ns: dict = {}
    exec(compile(src, rel_paths[-1] + ".ad.py", "exec"), ns)
    return ns


def block(tree):
    jax.tree_util.tree_map(lambda a: a.block_until_ready() if hasattr(a, "block_until_ready") else a, tree)
    return tree


def to_np(tree, dtype):
    def conv(a):
        arr = np.asarray(a)
        if np.issubdtype(arr.dtype, np.floating):
            return arr.astype(dtype)
        return arr

    return jax.tree_util.tree_map(conv, tree)


def to_jnp(tree, dtype=None):
    def conv(a):
        arr = jnp.asarray(a)
        if dtype is not None and jnp.issubdtype(arr.dtype, jnp.floating):
            return arr.astype(dtype)
        return arr

    return jax.tree_util.tree_map(conv, tree)


def summarize(times):
    arr = np.asarray(times, dtype=np.float64)
    med = float(np.percentile(arr, 50))
    q25 = float(np.percentile(arr, 25))
    q75 = float(np.percentile(arr, 75))
    p10 = float(np.percentile(arr, 10))
    p90 = float(np.percentile(arr, 90))
    return (med, (q75 - q25) / 2.0, p10, p90)


def fmt_stat(s, width=13):
    return f"{s[0]:.2f} ± {s[1]:.2f}".rjust(width)


def time_fn(fn, args, warmup=5, repeats=30, sync=False):
    for _ in range(warmup):
        out = fn(*args)
        if sync:
            block(out)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn(*args)
        if sync:
            block(out)
        times.append((time.perf_counter() - t0) * 1e3)
    return summarize(times), out


def max_tree_diff(a, b):
    if isinstance(a, dict):
        return max(max_tree_diff(a[k], b[k]) for k in a)
    return float(np.abs(np.asarray(a) - np.asarray(b)).max())


def time_jax_f32_and_f64(fn, jax_args64, repeats=30):
    jax.config.update("jax_enable_x64", True)
    j64 = jax.jit(fn)
    t64, out64 = time_fn(j64, jax_args64, warmup=5, repeats=repeats, sync=True)

    jax.config.update("jax_enable_x64", False)
    args32 = tuple(to_jnp(a, jnp.float32) for a in jax_args64)
    j32 = jax.jit(fn)
    tc0 = time.perf_counter()
    block(j32(*args32))
    jit32_ms = (time.perf_counter() - tc0) * 1e3
    t32, _ = time_fn(j32, args32, warmup=4, repeats=repeats, sync=True)
    jax.config.update("jax_enable_x64", True)
    return t64, t32, jit32_ms, out64


def bench_case(label, np_fn, np_args, tensy_fn, native_fn, lax_fn, jax_args, check_fn, repeats=30):
    t_np64, out_np64 = time_fn(np_fn, np_args, warmup=2, repeats=min(repeats, 15), sync=False)
    t_np32, _ = time_fn(np_fn, tuple(to_np(a, np.float32) for a in np_args), warmup=2, repeats=min(repeats, 15), sync=False)

    t_tj64, t_tj32, jit_tj32, out_tj64 = time_jax_f32_and_f64(tensy_fn, jax_args, repeats=repeats)
    t_nj64, t_nj32, jit_nj32, out_nj64 = time_jax_f32_and_f64(native_fn, jax_args, repeats=repeats)

    err_tj = check_fn(out_tj64, out_np64)
    err_nj = check_fn(out_nj64, out_np64)
    assert err_tj < 1e-10, f"{label}: tensy diff too large: {err_tj}"
    assert err_nj < 1e-10, f"{label}: native jax diff too large: {err_nj}"

    lax_str = "           -"
    if lax_fn is not None:
        t_lx64, t_lx32, _, out_lx64 = time_jax_f32_and_f64(lax_fn, jax_args, repeats=repeats)
        err_lx = check_fn(out_lx64, out_np64)
        assert err_lx < 1e-10, f"{label}: lax diff too large: {err_lx}"
        lax_str = fmt_stat(t_lx32, 12)

    ratio32 = t_tj32[0] / t_nj32[0]
    ratio64 = t_tj64[0] / t_nj64[0]
    print(
        f"{label:<26} | {fmt_stat(t_np32, 12)} | {fmt_stat(t_nj32, 12)} | "
        f"{fmt_stat(t_tj32, 12)} ({ratio32:4.2f}x) | {lax_str} | "
        f"{jit_nj32:5.0f}/{jit_tj32:5.0f}ms | "
        f"{fmt_stat(t_nj64, 12)} / {fmt_stat(t_tj64, 12)} ({ratio64:4.2f}x)"
    )
    print(
        f"  p10-p90 (ms, N={repeats:<2})       | "
        f"[{t_np32[2]:5.2f},{t_np32[3]:5.2f}] | [{t_nj32[2]:5.2f},{t_nj32[3]:5.2f}] | "
        f"[{t_tj32[2]:5.2f},{t_tj32[3]:5.2f}]          | "
        f"{('[' + f'{t_lx32[2]:4.2f},{t_lx32[3]:4.2f}' + ']').rjust(12) if lax_fn is not None else '            '} | "
        f"            | "
        f"[{t_nj64[2]:5.2f},{t_nj64[3]:5.2f}] / [{t_tj64[2]:5.2f},{t_tj64[3]:5.2f}]"
    )


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    print(f"JAX {jax.__version__} on {jax.devices()}  |  NumPy {np.__version__}  (median ± half-IQR ms; ratio = Tensy/Native)")
    print("-" * 155)
    print(
        f"{'Benchmark':<26} | {'NP f32':>12} | {'Nat f32':>12} | {'Tsy f32 (vs Nat)':>21} | "
        f"{'LAX f32':>12} | {'JIT Nat/Tsy':>11} | {'f64 Nat / Tsy (ratio)'}"
    )
    print("-" * 155)

    ns_gpt2 = compile_real_jax("examples/stdlib.tensy", "examples/gpt2.tensy")
    ns_gpt2_ad = compile_real_jax_src_ad("examples/stdlib.tensy", "examples/gpt2.tensy")
    ns_unet = compile_real_jax("examples/stdlib.tensy", "examples/unet.tensy")
    ns_unetr = compile_real_jax("examples/stdlib.tensy", "examples/unetr.tensy")

    rng = np.random.default_rng(1)

    # 1. GPT-2 loss
    p_gpt = g2.init(V=256, N=32, M=64, H=4, C=16, F=256, L=4)
    tk = rng.integers(0, 256, (4, 32))
    y = rng.integers(0, 256, (4, 32))
    bench_case(
        "GPT-2 loss (L=4 M=64 B=4)",
        lambda p, t, tgt: g2.gptloss(p, t, tgt)[0],
        (p_gpt, tk, y),
        ns_gpt2["gptloss"],
        native_jax.gpt2_loss,
        None,
        (to_jnp(pack_gpt2_weights(p_gpt)), to_jnp(tk), to_jnp(y)),
        lambda a, b: abs(float(a) - float(b)),
        repeats=30,
    )

    # 2. GPT-2 5-step AdamW + grad
    p_tr = g2.init(V=128, N=24, M=64, H=4, C=16, F=256, L=3)
    tk_tr = rng.integers(0, 128, (5, 4, 24))
    y_tr = rng.integers(0, 128, (5, 4, 24))
    bench_case(
        "GPT-2 train 5st (jax.grad)",
        lambda p, t, tgt: g2.gpttrain(p, t, tgt)[0],
        (p_tr, tk_tr, y_tr),
        ns_gpt2["gpttrain"],
        native_jax.gpt2_train,
        None,
        (to_jnp(pack_gpt2_weights(p_tr)), to_jnp(tk_tr), to_jnp(y_tr)),
        lambda a, b: max_tree_diff(a, pack_gpt2_weights(b)),
        repeats=20,
    )
    bench_case(
        "GPT-2 train 5st (src AD)",
        lambda p, t, tgt: g2.gpttrain(p, t, tgt)[0],
        (p_tr, tk_tr, y_tr),
        ns_gpt2_ad["gpttrain"],
        native_jax.gpt2_train,
        None,
        (to_jnp(pack_gpt2_weights(p_tr)), to_jnp(tk_tr), to_jnp(y_tr)),
        lambda a, b: max_tree_diff(a, pack_gpt2_weights(b)),
        repeats=20,
    )

    # 3. U-Net 1D
    w_unet = make_unet_weights(rng, c=4, ws=(16, 32, 64, 64, 128), k=4)
    x_unet = rng.normal(0, 1, (4, 256, 4))
    bench_case(
        "U-Net 1D (B=4 P=256)",
        unet_numpy.unet,
        (x_unet, w_unet),
        ns_unet["unet"],
        native_jax.unet_einsum,
        native_jax.unet_lax,
        (to_jnp(x_unet), to_jnp(w_unet)),
        max_tree_diff,
        repeats=30,
    )

    # 4. UNETR 1D
    w_unetr = make_unetr_weights(rng, a=2, m=64, h=4, c=16, f=128, fs=8, k=4, n=16)
    x_unetr = rng.normal(0, 1, (4, 256, 2))
    bench_case(
        "UNETR 1D (B=4 P=256 L=12)",
        unetr_numpy.unetr,
        (x_unetr, w_unetr),
        ns_unetr["unetr"],
        native_jax.unetr_einsum,
        native_jax.unetr_lax,
        (to_jnp(x_unetr), to_jnp(w_unetr)),
        max_tree_diff,
        repeats=30,
    )


if __name__ == "__main__":
    main()
