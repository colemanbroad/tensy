"""Compare programs compiled by Go with hand-written JAX on losses, gradients and speed. Run with just compare."""

import functools
import time

import jax
import jax.numpy as jnp
import numpy as np

from bench import native_jax
from bench.compiled import Function, leaves

rng = np.random.default_rng(0)

## Random weights with a standard deviation of 0.2.
def normal(*shape):
    return rng.normal(0, 0.2, shape)

def gpt2(b=4, pos=32, dim=64, h=4, f=256, vo=128, l=4):
    c = dim // h
    norm = lambda *lead: dict(g=1 + normal(*lead, dim), sh=normal(*lead, dim))
    at = dict(w=normal(l, 3, dim, h, c), bw=normal(l, 3, h, c), u=normal(l, h, c, dim), bu=normal(l, dim))
    ff = dict(wa=normal(l, dim, f), ba=normal(l, f), wb=normal(l, f, dim), bb=normal(l, dim))
    p = dict(we=normal(vo, dim), wp=normal(pos, dim), nf=norm(), bl=dict(n1=norm(l), n2=norm(l), at=at, ff=ff))
    return dict(p=p, tk=rng.integers(0, vo, (b, pos)), y=rng.integers(0, vo, (b, pos)))

def unet(b=2, p=256, c=2, k=3, ws=(16, 32, 64, 64, 64)):
    def conv(a, b):
        return dict(wa=normal(3, a, b), wb=normal(3, b, b), ga=1 + normal(b), sa=normal(b), gb=1 + normal(b), sb=normal(b))
    w = dict(inc=conv(c, ws[0]), wo=normal(ws[0], k), bo=normal(k))
    below = ws[4]
    for i in range(1, 5):
        skip = ws[4 - i]
        w[f"d{i}"] = conv(ws[i - 1], ws[i])
        w[f"u{i}"] = dict(wt=normal(2, below, skip), bt=normal(skip), k=conv(2 * skip, skip))
        below = skip
    return dict(w=w, x=normal(b, p, c), y=normal(b, p, k))

def unetr(b=2, n=16, a=1, m=32, h=4, c=8, f=64, s=8, k=3, l=12):
    res = lambda c: dict(wa=normal(3, c, c), wb=normal(3, c, c))
    resp = lambda a, b: dict(wa=normal(3, a, b), wb=normal(3, b, b), wp=normal(a, b))
    step = lambda c: dict(wt=normal(2, c, c), k=res(c))
    up = lambda a, b: dict(wt=normal(2, a, b), k=resp(2 * b, b))
    bl = dict(ga=1 + normal(l, m), sa=normal(l, m), gb=1 + normal(l, m), sb=normal(l, m), w=normal(l, 3, m, h, c), u=normal(l, h, c, m),
              bu=normal(l, m), wa=normal(l, m, f), ba=normal(l, f), wb=normal(l, f, m), bb=normal(l, m))
    vt = dict(we=normal(16, a, m), be=normal(m), pe=normal(n, m), gf=1 + normal(m), sf=normal(m), bl=bl)
    w = dict(vt=vt, e1=resp(a, s), t2=normal(2, m, 2 * s), t3=normal(2, m, 4 * s), t4=normal(2, m, 8 * s), s2a=step(2 * s), s2b=step(2 * s),
             s3=step(4 * s), u5=up(m, 8 * s), u4=up(8 * s, 4 * s), u3=up(4 * s, 2 * s), u2=up(2 * s, s), wo=normal(s, k), bo=normal(k))
    return dict(w=w, x=normal(b, 16 * n, a), y=normal(b, 16 * n, k))

## Turn a model into a loss against target values.
def squared(model):
    return lambda w, x, y: jnp.mean((model(x, w) - y) ** 2)

## Time functions in turn, so that a busy moment affects all of them. Returns the median milliseconds of each after a warmup.
def milliseconds(repeats, *fs):
    times = [[] for _ in fs]
    for _ in range(repeats):
        for f, t in zip(fs, times):
            start = time.perf_counter()
            jax.block_until_ready(f())
            t.append(1e3 * (time.perf_counter() - start))
    return [np.median(t[repeats // 6:]) for t in times]

def compare(example, loss, args, natives):
    cast = lambda dt: jax.tree.map(lambda x: jnp.asarray(x, dt if x.dtype == np.float64 else None), args)
    wide, narrow = cast(jnp.float64), cast(jnp.float32)
    steps = {name: jax.jit(jax.value_and_grad(f)) for name, f in natives.items()}
    source = f"stdlib {example}", loss, "--grad", next(iter(args))
    got = Function(*source, "--f64")(wide)
    value, tree = next(iter(steps.values()))(*wide.values())
    want = leaves(tree, "out_1")
    assert got.keys() == {"out_0", *want}, "the gradient has one array per weight"
    worst = max(np.abs(got[k] - x).max() / np.abs(x).max() for k, x in want.items())
    print(f"{example:6} f64  loss {got['out_0']:.13f} (Go) {value:.13f} (JAX)   largest relative difference over {len(want)} gradients {worst:.1e}")
    assert abs(got["out_0"] - value) < 1e-11 * abs(value) and worst < 1e-9, f"{example} differs from JAX"
    go = Function(*source)
    inputs, exe = go.inputs(narrow), go.program(narrow)[2]
    # A new lambda each time, since jit remembers functions it has compiled.
    builds = [lambda f=f: jax.jit(jax.value_and_grad(lambda *a: f(*a))).lower(*narrow.values()).compile() and None for f in natives.values()]
    for what, times in [
        ("run", milliseconds(30, lambda: exe.execute(inputs), *(functools.partial(f, *narrow.values()) for f in steps.values()))),
        ("compile", milliseconds(6, lambda: go.compile(narrow) and None, *builds)),
    ]:
        print(f"{example:6} f32  {what:8}" + "   ".join(f"{n} {t:.3g} ms" for n, t in zip(["Go", *steps], times)))

def main():
    compare("gpt2", "gptloss", gpt2(), {"JAX": native_jax.gpt2_loss})
    compare("unet", "unet_loss", unet(), {"JAX einsum": squared(native_jax.unet_einsum), "JAX conv": squared(native_jax.unet_lax), "JAX tuned": squared(native_jax.unet_tuned)})
    compare("unetr", "unetr_loss", unetr(), {"JAX einsum": squared(native_jax.unetr_einsum), "JAX conv": squared(native_jax.unetr_lax), "JAX tuned": squared(native_jax.unetr_tuned)})

if __name__ == "__main__":
    main()
