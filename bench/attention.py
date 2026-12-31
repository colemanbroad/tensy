"""Check fused attention against its definition, and time it on an NVIDIA GPU: python -m bench.attention

The checks divide a batch over all devices, the timings use one. See bench/attention.tensy for the kinds of attention.
"""

import functools
import sys

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec

sys.path.insert(0, "python")
import tensy
from bench.bridge import check, stand_in
from bench.compare import milliseconds
from bench.gpu import built

FILE = "bench/attention.tensy"
ROOM = 120 * 2**10  # MiB that a step may use

## How often a token at p reads one at k along an axis with n tokens, for each kind of attention.
def reads(kind, n, size=0, reach=0):
    p, k = np.arange(n)[:, None], np.arange(n)
    if kind == "loose":  # the border is repeated in the margin
        at = np.clip(p // size * size + np.arange(size + 2 * reach) - reach, 0, n - 1)
        return (at[:, None] == k[:, None]).sum(-1)
    far = size // 2
    return {"dense": lambda: p * k >= 0, "masked": lambda: abs(p - k) <= reach, "near": lambda: abs(p - k) <= reach,
            "blocks": lambda: p // size == k // size, "shifted": lambda: (p - far) // size == (k - far) // size}[kind]()

## Attention by its definition: q, k and v in Batch Token Head Channel, and what to add to the scores.
def attend(q, k, v, extra):
    p = jax.nn.softmax(jnp.einsum("bthc,bshc->bhts", q, k) / 8 + extra)
    return jnp.einsum("bhts,bshc->bthc", p, v)

def volume(kind, qkv, **sizes):
    a = reads(kind, qkv.shape[2], **sizes)
    times = np.einsum("ad,be,cf->abcdef", a * 1, a * 1, a * 1).reshape(len(a) ** 3, -1)
    q, k, v = qkv.reshape(*qkv.shape[:2], -1, *qkv.shape[-2:])
    return attend(q, k, v, jnp.where(times > 0, jnp.log(jnp.maximum(times, 1)), -jnp.inf)).reshape(qkv.shape[1:])

def text(kind, q, k, v, *more):
    t, s = np.arange(q.shape[1])[:, None], np.arange(k.shape[1])
    hide = lambda seen: jnp.where(seen, 0, -jnp.inf)
    if kind == "grouped":
        flat = attend(q.reshape(*q.shape[:2], -1, q.shape[-1]), *(jnp.repeat(x, q.shape[3], 2) for x in (k, v)), hide(s <= t))
        return flat.reshape(q.shape)
    extra = {"open": lambda: 0, "causal": lambda: hide(s <= t), "biased": lambda z: z + hide(s <= t),
             "padded": lambda long: hide(s < long[:, None, None, None])}[kind](*more)
    return attend(q, k, v, extra)

## The value and gradients of a loss of the result. Integers have no gradient.
def step(f, args):
    floats = tuple(i for i, x in enumerate(args) if x.dtype != jnp.int32)
    return jax.value_and_grad(lambda *a: ((f(*a).astype("f") + 1) ** 2).mean(), floats)

## Compare each kind with its definition, on a batch divided over all devices.
def correct():
    stand_in()
    module, n = tensy.load(FILE, "bench/bf16.plan", "bench/fused.plan"), len(jax.devices())
    print("on", n, jax.devices()[0].device_kind)
    split = lambda *dims: NamedSharding(jax.make_mesh((n,), ("device",)), PartitionSpec(*dims))
    draw = lambda i, *shape: jax.random.normal(jax.random.key(i), shape)
    q, k, v = (jax.device_put(draw(i, 2 * n, t, 3, 16), split("device")) for i, t in enumerate((62, 64, 64)))
    more = {"open": (), "causal": (), "biased": (draw(3, 3, 62, 64),), "padded": (jax.device_put(jnp.arange(2 * n) * 7 + 5, split("device")).astype("i"),), "grouped": ()}
    cases = {}
    for kind, extra in more.items():
        first = jax.device_put(draw(4, 2 * n, 62, 3, 2, 16), split("device")) if kind == "grouped" else q
        cases[kind] = getattr(module, kind), functools.partial(text, kind), (first, k, v, *extra)
    qkv = jax.device_put(draw(5, 3, 2 * n, 8, 8, 8, 3, 16), split(None, "device"))
    for kind, sizes in dict(dense={}, masked=dict(reach=2), blocks=dict(size=4), loose=dict(size=4, reach=2), near=dict(size=4, reach=2), shifted=dict(size=4)).items():
        cases[kind] = functools.partial(getattr(module, kind), **sizes), functools.partial(volume, kind, **sizes), (qkv,)
    for kind, (ours, theirs, args) in cases.items():
        run = jax.jit(step(ours, args)).lower(*args)
        assert "tensy.attention_back" in run.as_text(), f"{kind} is not fused"
        run = run.compile()
        check(kind, 3e-2, jax.jit(ours)(*args), jax.jit(theirs)(*args))
        check(f"gradient of {kind}", 6e-2, run(*args)[1], jax.jit(step(theirs, args))(*args)[1])
        assert "all-gather" not in run.as_text(), f"{kind}: a device computes attention for the batch of another"

## Time some functions, fused and written out, forward and with gradients.
def timed(title, cases):
    print(f"\n{title}")
    fuses, runs = tensy.fuses, {}
    for name, (f, args) in cases.items():
        for way in ("fused", "written out"):
            tensy.fuses = fuses if way == "fused" else lambda: False
            for what, g in (("forward", lambda *a: f(*a)), ("step", step(f, args))):  # JAX would reuse the trace of f itself
                run, seconds, size = built(g, args)
                if size < ROOM:
                    runs[f"{name:22} {way:12} {what:8}"] = run, seconds, size
                else:
                    print(f"{name:22} {way:12} {what:8} needs {size:.0f} MiB")
    tensy.fuses = fuses
    for (name, (_, seconds, size)), t in zip(runs.items(), milliseconds(20, *(run for run, _, _ in runs.values()))):
        print(f"{name} {t:9.2f} ms   memory {size:7.0f} MiB   compile {seconds:5.1f} s", flush=True)

def times():
    module, draw = tensy.load(FILE, "bench/bf16.plan"), lambda *shape: jax.random.normal(jax.random.key(0), shape, jnp.bfloat16)
    b, t = 8, 4096
    q, k, v = draw(3, b, t, 12, 64)
    timed(f"{b} texts of {t} tokens, 12 heads", {
        "open": (module.open, (q, k, v)), "causal": (module.causal, (q, k, v)),
        "biased": (module.biased, (q, k, v, draw(12, t, t))), "padded": (module.padded, (q, k, v, jnp.full(b, t - 100, "i")))})
    for b, n in (8, 16), (1, 32):
        qkv = draw(3, b, n, n, n, 12, 64)
        cases = {"dense": (module.dense, {}), "dense, reach 4": (module.masked, dict(reach=4)),
                 "blocks of 8": (module.blocks, dict(size=8)), "blocks of 8, shifted": (module.shifted, dict(size=8))}
        for size in 4, 8:
            cases[f"blocks of {size}, margin 4"] = module.loose, dict(size=size, reach=4)
            cases[f"blocks of {size}, reach 4"] = module.near, dict(size=size, reach=4)
        timed(f"{b} volumes of {n}³ tokens, 12 heads", {name: (functools.partial(f, **sizes), (qkv,)) for name, (f, sizes) in cases.items()})

def main():
    correct()
    if jax.default_backend() != "cpu":
        times()

if __name__ == "__main__":
    main()
