# A short tour of Tensy

Open [play.tensy](../play.tensy). If you tried the dot product in the
[quickstart](../README.md#try-it), restore the function below first.
Each row of the input is a point on a 3–4–5 triangle. Let's work out
where the nine numbers in the output come from.

```tensy
distances(x[i d])
    delta = x - x{j=i}
    sqrt(sum{d} delta^2)
```

```text
      C (0,4)              A  B  C
      |\                A  0  3  4
    4 | \ 5             B  3  0  5
      |  \              C  4  5  0
(0,0) A---B (3,0)
        3
```

In `x[i d]`, `i` picks a point and `d` picks a coordinate. Writing
**`x{j=i}`** on the right renames `i` to `j`. Now `i` and `j` vary
independently, while the shared `d` keeps the coordinates lined up.

Take row B, column C. Subtracting `(0, 4)` from `(3, 0)` gives
`(3, -4)`. Square those differences, sum over `d`, and take the square
root to get **5**. The same expression does this for every pair `[i j]`.

## Predict the shape

In [play.tensy](../play.tensy), **replace `x{j=i}` with `x`**. Before you
rerun `uv run play.py`, make a prediction. Will you get three zeros or nine?

<details>
<summary>Check your prediction</summary>

Three. Both sides now use `i`, so each point is paired only with itself.
Summing over `d` leaves a vector `[i]`. Restore the rename and you get
all nine pairs again.

For a second experiment, change the last line to `sum{d} abs(delta)`.
If you can only walk horizontally and vertically, the trip from B to C
now takes 7 units. The other two sides stay the same.

</details>

## What if you only care about neighbors?

Imagine a million points. Computing a trillion distances is a lot of
work if you already know which pairs are connected. Let's try a smaller
version. Keep just the two short sides of our triangle. A has two
neighbors. B and C have one each.

```tensy
neighbor_distances(x[i d], nbr : [i e]&i)
    delta = x - x[i=nbr]
    sqrt(sum{d} delta^2)
```

Each row of `nbr` lists the neighbors of point `i`. Each entry has type
`&i`, a reference to a point. Notice the brackets. The braces in
`x{j=i}` renamed an index. The square brackets in **`x[i=nbr]`** look
up the coordinates of just the listed neighbors.

The result has shape `[i e]`, one distance per neighbor `e` of each point
`i`. The same function works for rectangular tables and **ragged** ones
like ours, where the length of `e` depends on `i`.
[Graph attention](../examples/graph_rows.tensy) uses the same idea.

<details>
<summary>Run it with neighbor lists of lengths 2, 1, 1</summary>

Append `neighbor_distances` to [play.tensy](../play.tensy). In
[play.py](../play.py), add these lines inside `main()` just after the
assignment to `points`.

```python
    nbr = jnp.array([1, 2, 0, 0])  # A visits B and C, B visits A, C visits A
    rows = {"e": functions["pack_rows"]([2, 1, 1])}
    print(functions["neighbor_distances"](points, nbr, _rows=rows))
```

Run `uv run play.py` again. The first line is `[3. 4. 3. 4.]`.
The four distances are [packed together](dependent-indices.md#specializing-a-generic-function)
with no padding.

</details>

## From distances to attention

[Scaled dot-product attention](../examples/stdlib.tensy) also compares every
pair. This time we want a similarity score between each query `t` and
each key `s`.

```tensy
attn(q[t d ...], k[s d ...], v[s e ...])
    z = q *d k / sqrt(d)
    a = softmax{s}(z)
    a *s v
```

Read `q *d k` as **multiply and sum over `d`**. Dividing by the square
root of the vector length `d` gives a scaled score for each pair
`[t s]`. Softmax turns each query's scores into weights over
`s`. The last line uses those weights to average the value vectors,
leaving `[t e]`. The `...` lets extra indices like batch and head pass
through all three lines.

Look for `{pos'=pos}` in [GPT-2](../examples/gpt2.tensy). It's the triangle
trick again. Each token can compare itself to every token, and the mask
`pos' ≤ pos` hides the ones in the future.

### Call Tensy from JAX

From the repository root, run this in a Python environment with JAX installed.
The function takes JAX arrays and works with both `jit` and `grad`.

```python
import jax
import jax.numpy as jnp
from tensy.tojax import load_files

attn = jax.jit(load_files(["examples/stdlib.tensy"])["attn"])
q = jnp.eye(2)
k = jnp.array([[1., 0.], [0., 1.], [1., 1.]])
v = jnp.array([[1.], [2.], [3.]])

print(attn(q, k, v))  # two queries, one output per query
print(jax.grad(lambda q: attn(q, k, v).sum())(q))
```

## Explore

**See the shapes as you edit.** With the [language server](../tree-sitter-tensy/README.md),
hover over both occurrences of `delta` in the original [play.tensy](../play.tensy).
At its definition you'll see `[i d j]float`. Inside `sum{d}`, you're looking
at one coordinate at a time, so you'll see `[i j]float`. Jump to the
definition of `d` to find it in the function signature.

You can also inspect shapes from the repository root with Python 3.10+
and no extra packages.

```sh
python3 -m tensy shapes play.tensy
python3 -m tensy check examples/*.tensy
```

The second command checks all the examples together. Success is silent.

**Make waves in the browser.** With Go 1.27 and a C toolchain, run the
local visual REPL from the repository root.

```sh
go -C go run ./cmd/tensy repl
```

Open [localhost:8787](http://127.0.0.1:8787) and press **Run** on
**2D Wave Interference**. Change `18.0` to `32.0` in the line defining
`k` and run it again to see the waves get closer together.
The first launch may download the OpenXLA CPU plugin. The Go backend
compiles a subset of Tensy to StableHLO. Use Python/JAX for packed rows.

**Read a bigger example.** [U-Net](../examples/unet_levels.tensy) saves a
different-sized tensor at each level on the way down and reads them
in reverse on the way up. The [scan guide](dependent-indices.md#scanning-a-pyramid)
walks through the shapes.

For reference, see the [grammar](grammar.md), [index semantics](index-semantics.md),
[precision policies](precision.md), and [design sketches](research/example-review.md).
