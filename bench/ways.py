"""Time the same operations written in several ways, next to hand-written JAX: python -m bench.ways

A GPU uses 16 bits and large arrays. A CPU only checks that all ways agree.
"""

import functools
import sys

import jax
import jax.numpy as jnp

sys.path.insert(0, "python")
import tensy
from bench.attention import step
from bench.bridge import worst
from bench.compare import milliseconds
from bench.gpu import built

GPU = jax.default_backend() != "cpu"

def conv(x, w):
    return jax.lax.conv_general_dilated(x, w, [1], [(1, 1)], dimension_numbers=("NWC", "WIO", "NWC"))

def attention(q, k, v):
    p = jax.nn.softmax(jnp.einsum("bhpd,bhsd->bhps", q, k) / q.shape[-1] ** 0.5)
    return jnp.einsum("bhps,bhsd->bhpd", p, v)

## Sums are in 32 bits, as in Tensy. In 16 bits, they were off by 17 % on a CPU.
def histogram(y, x):
    return jnp.zeros(256).at[x].add(y.astype("f")).astype(y.dtype)

def loop(x, w):
    y = jax.lax.fori_loop(0, 50, lambda _, x: jnp.tanh(x @ w), x)
    return (y**2).sum() + (y**3).sum()

## x is in Position Channel Batch, as in Tensy.
def mixer(x, w, r):
    y = jnp.moveaxis(x, 1, 2)
    z = (y - y.mean(-1, keepdims=True)) / jnp.sqrt(y.var(-1, keepdims=True) + 1e-5)
    return x + jnp.moveaxis(jax.nn.gelu(z @ w, approximate=False) @ r, 2, 1)

## The ways to write each operation, the same in JAX, and its arguments.
def cases(module):
    dtype, draw = jnp.bfloat16 if GPU else jnp.float32, lambda *shape: 0.1 * jax.random.normal(jax.random.key(0), shape)
    cast = lambda *xs: [x.astype(dtype) for x in xs]
    n = 2**22 if GPU else 2**10
    b, p, c = (16, 2048, 64) if GPU else (2, 16, 8)
    hist = {name: functools.partial(getattr(module, name), k=256) for name in ("hist_compare", "hist_table")}
    f = lambda *names: {name: getattr(module, name) for name in names}
    return [
        (f("conv_library", "conv_steps"), conv, cast(draw(8 * b, p, 4 * c), draw(3, 4 * c, 4 * c))),
        (f("attn_library", "attn_turned", "attn_by_hand"), attention, cast(*draw(3, b, 8, p, c))),
        (hist, histogram, [*cast(draw(n)), jax.random.randint(jax.random.key(1), n, 0, 256, "i")]),
        (f("loop_once", "loop_twice"), loop, cast(draw(p, 8 * c), 0.3 * draw(8 * c, 8 * c))),  # larger weights would amplify rounding
        (f("mixer", "mixer_around"), mixer, cast(draw(p, 8 * c, b), draw(8 * c, 32 * c), draw(32 * c, 8 * c)))]

def main():
    module = tensy.load("bench/ways.tensy", *["bench/bf16.plan"] * GPU)
    limit, wrong = 0.1 if GPU else 1e-3, []
    for ours, theirs, args in cases(module):
        runs = {name: built(step(f, args), args) for name, f in {**ours, "JAX": theirs}.items()}
        want = runs["JAX"][0]()
        for (name, (run, seconds, size)), t in zip(runs.items(), milliseconds(20, *(run for run, _, _ in runs.values()))):
            far = worst(run(), want)
            wrong += [name] * (not far < limit)
            print(f"{name:14} {t:9.2f} ms   memory {size:7.0f} MiB   compile {seconds:5.1f} s   off by {far:.1e}", flush=True)
    assert not wrong, f"{wrong} differ from JAX"

if __name__ == "__main__":
    main()
