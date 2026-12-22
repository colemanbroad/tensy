"""Check JIT and gradients, then time both traversal orders of a diamond DAG."""

from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tensy.tojax import PackedTensor, load_files  # noqa: E402


def time_ms(run, repeats):
    for _ in range(5):
        run()
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        run()
        times.append((perf_counter_ns() - start) / 1e6)
    return median(times)


def main():
    ns = load_files([str(ROOT / "examples/diamond.tensy")])
    parents = dict(b="a", c="a", d=("b", "c"))
    rng = np.random.default_rng(16)
    n = 256
    b, c = rng.integers(0, 17, size=(2, n))
    rows = [(i, j, k) for i in range(n) for j in range(b[i]) for k in range(c[i])]
    d = rng.integers(0, 9, len(rows))
    data = [rng.normal(size=width).astype(np.float32) for width in d]
    print(jax.devices()[0], n, "roots,", len(rows), "cells,", sum(d), "values")
    for branch, sizes, col in [("left", b, 1), ("right", c, 2)]:
        name = "diamond_" + branch
        entry = ns[name].specialize(parents)
        fn = jax.jit(entry)
        starts = np.cumsum(sizes) - sizes
        expected = np.zeros(sum(sizes))
        weights = rng.normal(size=len(expected)).astype(np.float32)
        grad = jax.jit(jax.grad(lambda x, layout: jnp.dot(fn(x, _layout=layout), weights)))
        deriv = []
        for cell, entries in zip(rows, data):
            group = starts[cell[0]] + cell[col]
            expected[group] += entries.sum(dtype=np.float64)
            deriv.append(np.full(entries.shape, weights[group]))
        for order in ("abcd", "acbd"):
            ids = sorted(range(len(rows)), key=lambda i: tuple(rows[i]["abc".index(a)] for a in order[:3]))
            lengths = dict(a=n, b=b, c=c, d=d[ids])
            x = jax.device_put(np.concatenate([data[i] for i in ids]))

            def pack():
                return entry.pack(lengths, order)

            layout = jax.device_put(pack())
            np.testing.assert_allclose(fn(x, _layout=layout), expected, rtol=1e-5, atol=2e-5)
            np.testing.assert_array_equal(grad(x, layout), np.concatenate([deriv[i] for i in ids]))
            tensor = PackedTensor(x, lengths, parents, order)

            def loss(values):
                return jnp.dot(ns[name](tensor.with_values(values)).values, weights)

            np.testing.assert_array_equal(jax.jit(jax.grad(loss))(x), np.concatenate([deriv[i] for i in ids]))
            np.testing.assert_allclose(ns[name](tensor).values, expected, rtol=1e-5, atol=2e-5)
            setup = time_ms(pack, 20)
            kernel = time_ms(lambda: fn(x, _layout=layout).block_until_ready(), 100)
            call = time_ms(lambda: ns[name](tensor).values.block_until_ready(), 100)
            print(f"{branch:5} {order}  layout {setup:.3f} ms  reduction {kernel:.3f} ms  call {call:.3f} ms")

    # Broadcast two independently packed inputs over the per-root product.
    branches = np.random.default_rng(17)
    left = PackedTensor(jax.device_put(branches.normal(size=sum(b)).astype(np.float32)),
                        dict(a=n, b=b), dict(b="a"))
    right = PackedTensor(jax.device_put(branches.normal(size=sum(c)).astype(np.float32)),
                         dict(a=n, c=c), dict(c="a"))
    pairs = ns["diamond_pairs"]
    li = np.repeat(np.arange(sum(b)), np.repeat(c, b))
    ri = np.concatenate([np.tile(np.arange(end - width, end), count)
                         for end, width, count in zip(np.cumsum(c), c, b)])
    lv, rv = np.asarray(left.values), np.asarray(right.values)
    np.testing.assert_allclose(pairs(left, right).values, lv[li] * rv[ri])

    def objective(l, r):
        return pairs(left.with_values(l), right.with_values(r)).values.sum()

    dl, dr = jax.jit(jax.grad(objective, (0, 1)))(left.values, right.values)
    np.testing.assert_allclose(dl, np.bincount(li, rv[ri], minlength=len(lv)), atol=3e-6)
    np.testing.assert_allclose(dr, np.bincount(ri, lv[li], minlength=len(rv)), atol=3e-6)
    entry = pairs.specialize(dict(b="a", c="a"))
    layout = jax.device_put(entry.pack(dict(a=n, b=b, c=c)))
    kernel = jax.jit(entry)
    direct = time_ms(lambda: kernel(left.values, right.values, _layout=layout).block_until_ready(), 100)
    joined = time_ms(lambda: pairs(left, right).values.block_until_ready(), 100)
    print(f"pairs {len(li)} cells  kernel {direct:.3f} ms  call {joined:.3f} ms")

    # Select whole roots with replacement. Each input gradient counts
    # how often its root was selected, even when it has no siblings.
    pick = rng.integers(0, n, n, dtype=np.int32)
    roots = np.repeat([t[0] for t in rows], d)
    x = jax.device_put(np.concatenate(data))
    split = np.split(np.asarray(x), np.cumsum(np.bincount(roots, minlength=n))[:-1])
    expected = np.concatenate([split[i] for i in pick])
    lengths = dict(a=n, b=b, c=c, d=d, s=n)

    gather = ns["diamond_pick"].specialize(parents)

    def prepare():
        return gather.pack(lengths, pick=pick)

    layout = jax.device_put(prepare())
    select = jax.jit(gather)
    grad = jax.jit(jax.grad(lambda x, layout: select(x, _layout=layout).sum()))
    np.testing.assert_array_equal(select(x, _layout=layout), expected)
    np.testing.assert_array_equal(grad(x, layout), np.bincount(pick, minlength=n)[roots])
    setup = time_ms(prepare, 20)
    kernel = time_ms(lambda: select(x, _layout=layout).block_until_ready(), 100)
    print(f"pick {len(expected)} values  layout {setup:.3f} ms  gather {kernel:.3f} ms")


if __name__ == "__main__":
    main()
