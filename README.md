# Tensy

**What if the axis names in `einsum` worked everywhere?**

Tensy is an experimental language for tensor math. It checks shapes by
axis name and compiles to JAX, including support for [`jit` and `grad`](docs/tour.md#call-tensy-from-jax).

## Pairwise distances

Here's one way to compare every pair of rows in PyTorch or JAX.

```python
def distances(x):
    delta = x[:, None, :] - x[None, :, :]
    return (delta**2).sum(-1) ** 0.5
```

The same function in [Tensy](play.tensy) names the rows `i` and the coordinates `d`.

```tensy
distances(x[i d])
    delta = x - x{j=i}
    sqrt(sum{d} delta^2)
```

`x{j=i}` renames the row axis on the right. Now `i` and `j` vary independently
while `d` keeps coordinates aligned. Sum over `d` to get one distance per pair `[i j]`.

## Try it

[uv](https://docs.astral.sh/uv/) handles Python and JAX. A CPU is enough.

```sh
git clone git@github.com:colemanbroad/tensy.git
cd tensy
uv run play.py
```

You'll get the distances between the corners of a 3–4–5 triangle.

```text
[[0. 3. 4.]
 [3. 0. 5.]
 [4. 5. 0.]]
```

**Try dot products.** In [play.tensy](play.tensy), replace the two
indented lines with `x *d x{j=i}` and rerun `uv run play.py`.
The diagonal becomes `0, 9, 16`. The `*d` means multiply and sum over `d`,
just like `einsum("id,jd->ij", x, x)`.

## [Attention](examples/stdlib.tensy)

```tensy
attn(q[t d ...], k[s d ...], v[s e ...])
    z = q *d k / sqrt(d)
    a = softmax{s}(z)
    a *s v
```

Each query `t` scores every key `s`. `softmax{s}` normalizes over keys.
Then `a *s v` takes a weighted average of the values, one vector per
query. The `...` lets batch and head axes pass through.

[Take the short tour](docs/tour.md) ·
[Explore GPT-2](examples/gpt2.tensy) ·
[See shapes in your editor](tree-sitter-tensy/README.md) ·
[Give feedback](https://github.com/colemanbroad/tensy/issues/new?template=feedback.md)
