"""Compare direct record operations with lifted scalar calls under JAX."""
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tensy.infer import analyze
from tensy.tojax import JaxCompiler


SOURCE = """type Linear
    weight : [i o]float
    bias   : [o]float

linear(w[i o ...], b[o ...]) = Linear(weight=w, bias=b)
scale(a[...], p : [...]Linear) = a * p

reference(a[e], w[e i o], b[o]) = sum{e} scale(a, linear(w, b))
ensemble(w[e i o], b[o]) = Linear(weight=w, bias=b)
mix(a[e], p : [e]Linear) = a *e p
weighted(a[e], p : [e]Linear) = sum{e} (a * p)
average(p : [e]Linear) = mean{e} p
"""


def packed_messages():
    from bench.packed_rows import median_ms

    paths = [Path(__file__).resolve().parents[1] / "examples" / f"{p}.tensy"
             for p in ("stdlib", "graph_rows")]
    files = [(str(p), p.read_text()) for p in paths]
    files.append(("expanded.tensy", """expanded(a[v e], msg : [v e]Message)
    e : [v]int
    sum{e} a * msg
by_vertex(g[v], msg : [v e]Message)
    e : [v]int
    sum{e} g * msg
build(a[v e], s[v], x[d v e])
    e : [v]int
    aggregate(a, Message(score=s, value=x))
flat_neighbors(x[v d], src : [v e]&v, weight[v e])
    e : [v]int
    weight *e x[v=src]
"""))
    analysis = analyze(files)
    assert not analysis.diags, analysis.diags
    ns = JaxCompiler(analysis).load()

    def contract(a, m, rows):
        return ns["aggregate"](a, m, _rows={"e": rows})

    def reference(a, m, rows):
        sizes, ids = rows
        def reduce(x):
            return jax.ops.segment_sum(x, ids, sizes.size, indices_are_sorted=True)
        return dict(score=reduce(a * m["score"]), value=reduce(a[:, None] * m["value"]))

    def build(a, m, rows):
        return ns["build"](a, m["score"], m["value"], _rows=rows)

    def build_reference(a, m, rows):
        return reference(a, dict(score=m["score"][rows[1]], value=m["value"].T), rows)

    def neighbors(weight, x, layout):
        src, rows = layout
        graph = ns["make_graph"](x, src, weight, _rows={"e": rows})
        return ns["neighbors"](graph, _rows={"e": rows})

    def flat_neighbors(weight, x, layout):
        src, rows = layout
        return ns["flat_neighbors"](x, src, weight, _rows=rows)

    def neighbors_reference(weight, x, layout):
        src, (sizes, ids) = layout
        return jax.ops.segment_sum(weight[:, None] * x[src], ids, sizes.size, indices_are_sorted=True)

    def picked(weight, x, data):
        src, layout = data
        graph = dict(x=x, edges=dict(src=src, weight=weight))
        return ns["pick_then_reduce"](graph, _layout=layout)

    def pick_first(weight, x, data):
        src, rows, edges = data
        return neighbors_reference(weight[edges], x, (src[edges], rows))

    def reduce_then_pick(weight, x, data):
        src, rows, pick = data
        graph = dict(x=x, edges=dict(src=src, weight=weight))
        return ns["reduce_then_pick"](graph, pick, _rows={"e": rows})

    def reduce_first(weight, x, data):
        src, rows, pick = data
        return neighbors_reference(weight, x, (src, rows))[pick]

    def gradient(fn):
        def loss(a, m, rows):
            out = fn(a, m, rows)
            return sum(jnp.sum(x**2) for x in jax.tree.leaves(out))
        return jax.grad(loss, argnums=(0, 1))

    def compare(out, expected):
        assert jax.tree.structure(out) == jax.tree.structure(expected)
        for x, y in zip(jax.tree.leaves(out), jax.tree.leaves(expected)):
            np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5, equal_nan=False)

    rng = np.random.default_rng(42)
    for lengths in ([], [0, 0], [2, 0, 1], rng.integers(0, 17, 512)):
        n = sum(lengths)
        def draw(shape):
            return rng.normal(size=shape).astype(np.float32)
        args = jax.device_put((draw(n), dict(score=draw(n), value=draw((n, 16))), ns["pack_rows"](lengths)))
        a, m, rows = args
        expected = reference(*args)
        compare(jax.jit(contract)(*args), expected)
        compare(ns["expanded"](a, m, _rows=rows), expected)
        g = jnp.asarray(draw(len(lengths)))
        compare(ns["by_vertex"](g, m, _rows=rows), reference(g[rows[1]], m, rows))
        inputs = (a, dict(score=g, value=m["value"].T), rows)
        compare(build(*inputs), build_reference(*inputs))
        compare(jax.jit(gradient(build))(*inputs), gradient(build_reference)(*inputs))
        compare(jax.jit(gradient(contract))(*args), gradient(reference)(*args))

        src = rng.integers(0, max(len(lengths), 1), n, dtype=np.int32)
        graph_args = jax.device_put((a, draw((len(lengths), 16)), (src, rows)))
        expected = neighbors_reference(*graph_args)
        compare(jax.jit(neighbors)(*graph_args), expected)
        compare(jax.jit(flat_neighbors)(*graph_args), expected)
        compare(jax.jit(gradient(neighbors))(*graph_args), gradient(neighbors_reference)(*graph_args))

    pick = rng.integers(0, len(lengths), 128, dtype=np.int32)
    sizes = dict(v=len(lengths), e=lengths, s=len(pick))

    def prepare():
        return ns["pack_pick_then_reduce"](sizes, pick=pick)

    weights, x, (src, rows) = graph_args
    offsets = np.r_[0, np.cumsum(lengths)]
    edges = np.concatenate([np.arange(offsets[i], offsets[i+1], dtype=np.int32) for i in pick])
    subset = jax.device_put((weights, x, (src, ns["pack_rows"](lengths[pick]), edges)))
    selected = jax.device_put((weights, x, (src, prepare())))
    full = jax.device_put((weights, x, (src, rows, pick)))
    compare(jax.jit(reduce_then_pick)(*full), reduce_first(*full))
    compare(jax.jit(gradient(reduce_then_pick))(*full), gradient(reduce_first)(*full))
    compare(jax.jit(picked)(*selected), reduce_first(*full))
    compare(pick_first(*subset), reduce_first(*full))
    compare(jax.jit(gradient(picked))(*selected), gradient(reduce_first)(*full))
    print(f"{len(pick)} picks, {lengths[pick].sum()} selected edges, host layout {median_ms(prepare):.4f} ms")
    print(jax.devices()[0], len(lengths), "vertices,", n, "edges, 16 features")
    for name, fn, data in [("Tensy", contract, args), ("JAX", reference, args),
                           ("Tensy build + sum", build, inputs),
                           ("JAX build + sum", build_reference, inputs),
                           ("Tensy neighbors", neighbors, graph_args),
                           ("Tensy flat", flat_neighbors, graph_args),
                           ("JAX neighbors", neighbors_reference, graph_args),
                           ("Tensy pick first", picked, selected),
                           ("JAX pick first", pick_first, subset),
                           ("Tensy reduce first", reduce_then_pick, full),
                           ("JAX reduce first", reduce_first, full)]:
        times = []
        for f in (fn, gradient(fn)):
            run = jax.jit(f).lower(*data).compile()
            times.append(median_ms(lambda: jax.block_until_ready(run(*data)), 100))
        print(f"{name}: forward {times[0]:.4f} ms, gradient {times[1]:.4f} ms")


def main():
    analysis = analyze([("records.tensy", SOURCE)])
    assert not analysis.diags, analysis.diags
    ns = {}
    exec(JaxCompiler(analysis).compile(), ns)

    def combine(a, w, b):
        return ns["mix"](a, ns["ensemble"](w, b))

    run = jax.jit(combine)
    grad_bias = jax.jit(jax.grad(lambda a, w, b: combine(a, w, b)["bias"].sum(), argnums=2))
    # Equal lengths hide accidental positional alignment. Unequal lengths expose it.
    for e in (2, 4):
        a = jnp.arange(1, e + 1, dtype=jnp.float32)
        w = jnp.arange(e * 3 * 2, dtype=jnp.float32).reshape(e, 3, 2)
        b = jnp.array([1., 2.])
        models = ns["ensemble"](w, b)
        np.testing.assert_array_equal(models["bias"], np.broadcast_to(b, (e, 2)))
        result = run(a, w, b)
        reference = ns["reference"](a, w, b)
        direct = ns["weighted"](a, models)
        avg = ns["average"](models)
        for key in models:
            np.testing.assert_array_equal(result[key], reference[key])
            np.testing.assert_array_equal(direct[key], reference[key])
            np.testing.assert_array_equal(avg[key], models[key].mean(axis=0))
        np.testing.assert_array_equal(result["weight"], np.einsum("e,eio->io", a, w))
        np.testing.assert_array_equal(result["bias"], a.sum() * b)
        np.testing.assert_array_equal(grad_bias(a, w, b), np.full_like(b, a.sum()))
        print(f"{e} models, bias {result['bias']}, shared bias gradient {grad_bias(a, w, b)}")


if __name__ == "__main__":
    main()
    packed_messages()
