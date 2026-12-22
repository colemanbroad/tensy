"""Compare packed means with handwritten JAX, and attention on edge lists and packed rows.

Run with python -B bench/packed_rows.py in an environment with JAX and NumPy.
"""
from pathlib import Path
import sys
from time import perf_counter_ns

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tensy.tojax import load_files  # noqa: E402


def median_ms(f, repeats=30):
    for _ in range(5):
        f()
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        f()
        times.append(perf_counter_ns() - start)
    return np.median(times) / 1e6


def benchmark_mean(ns):
    rng = np.random.default_rng(16)
    lengths = rng.integers(1, 16, size=512)
    args = jax.device_put((rng.normal(size=(lengths.sum(), 16)), ns["pack_rows"](lengths)))

    def reference(x, rows):
        n, owners = rows
        return jax.ops.segment_sum(x, owners, n.size, indices_are_sorted=True) / n[:, None]

    def checked(x, rows):
        ns["_packed_assert"](rows[0] > 0, "empty row")
        return reference(x, rows)

    def generated(x, rows):
        return ns["sequence_mean"](x, _rows=rows)

    def gradient(fn):
        return jax.grad(lambda x, rows: jnp.sum(fn(x, rows) ** 2))

    print(f"mean: {len(lengths)} rows, {lengths.sum()} tokens, 16 features")
    for label, transform in [("forward", lambda f: f), ("gradient", gradient)]:
        funcs = [jax.jit(transform(f)) for f in (reference, checked, generated)]
        expected = funcs[0](*args)
        for fn in funcs[1:]:
            np.testing.assert_allclose(fn(*args), expected, rtol=1e-10, atol=1e-10)
        times = [median_ms(lambda: fn(*args).block_until_ready(), 100) for fn in funcs]
        print(f"{label:8} JAX {times[0]:.4f} ms  checked JAX {times[1]:.4f} ms  Tensy {times[2]:.4f} ms")


def main():
    jax.config.update("jax_enable_x64", True)
    paths = [str(ROOT / "examples" / name) for name in ("stdlib.tensy", "graph.tensy", "graph_rows.tensy", "dependent.tensy")]
    ns = load_files(paths)
    edge = jax.jit(ns["gat"])
    packed = jax.jit(ns["gat_rows"])
    rng = np.random.default_rng(42)
    print(jax.__version__, jax.devices()[0], "float64")
    benchmark_mean(ns)
    n, edges, width = 512, 4096, 16
    x, w, a, b = [jax.device_put(rng.normal(size=s) * 0.3)
                  for s in [(n, width), (width, width), (width,), (width,)]]
    src = rng.integers(n, size=edges, dtype=np.int32)
    for case in ("uniform", "uneven", "hub"):
        # Give every destination a neighbor so the edge-list denominator is nonzero.
        if case == "uniform":
            dst = np.tile(np.arange(n, dtype=np.int32), edges // n)
        else:
            dst = np.concatenate((np.arange(n, dtype=np.int32),
                                  rng.integers(n, size=edges - n, dtype=np.int32)))
            if case == "hub":
                dst[n:n + edges // 2] = 0
        rng.shuffle(dst)

        def group():
            ids = np.argsort(dst, kind="stable")
            return src[ids], ns["pack_rows"](np.bincount(dst, minlength=n))

        sources, layout = group()
        flat, rows = jax.device_put((sources, layout))
        sr, ds = jax.device_put((src, dst))

        def by_edge(x, w, a, b):
            return edge(x, sr, ds, w, a, b)

        def by_row(x, w, a, b):
            return packed(x, flat, w, a, b, _rows={"e": rows})

        args = x, w, a, b
        np.testing.assert_allclose(by_row(*args), by_edge(*args), rtol=1e-10, atol=1e-10)
        def gradients(fn):
            return jax.grad(lambda *xs: jnp.sum(fn(*xs) ** 2), argnums=(0, 1, 2, 3))(*args)

        for actual, expected in zip(gradients(by_row), gradients(by_edge)):
            np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)

        def from_unsorted():
            s, r = group()
            packed(x, s, w, a, b, _rows={"e": r}).block_until_ready()

        print(f"{case:8} max degree {layout[0].max():4d}  "
              f"edges {median_ms(lambda: by_edge(*args).block_until_ready()):.3f} ms  "
              f"packed {median_ms(lambda: by_row(*args).block_until_ready()):.3f} ms  "
              f"group {median_ms(group):.3f} ms  "
              f"group + packed {median_ms(from_unsorted):.3f} ms")


if __name__ == "__main__":
    main()
