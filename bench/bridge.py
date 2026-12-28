"""Check the Python bridge against JAX, inside jit, grad and scan. Run with just bridge."""

import sys
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "python")
import tensy
from bench import native_jax
from bench.compare import gpt2, squared, unet, unetr

# In 32 bits, rounding can move a unit across the kink of a relu. It does not with these weights.
MODELS = (("gpt2", "gptloss", gpt2(), native_jax.gpt2_loss), ("unet", "unet_loss", unet(), squared(native_jax.unet_lax)),
          ("unetr", "unetr_loss", unetr(), squared(native_jax.unetr_lax)))

PROGRAM = """
index
    n : Batch
    d : Channel

type P
    w : [d k]float
    b : [k]float

# Several results, a position and an integer that sets the number of steps.
mixed(p : P, x[n d], at : [n]&k, steps : int)
    |step| = steps
    y = fold step with y = x *d p.w + p.b:
        sin(y)
    y[k=at], at + 1, P(w=2 * p.w, b=p.b^2)

none() = [i: 1.0, 2.0]
"""

## The largest relative difference between two trees.
def worst(got, want):
    assert jax.tree.structure(got) == jax.tree.structure(want), f"{jax.tree.structure(got)} is not {jax.tree.structure(want)}"
    return max(float(jnp.abs(a - b).max() / jnp.abs(b).max()) for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want)))

def mixed(p, x, at, steps):
    y = x @ p["w"] + p["b"]
    for _ in range(steps):
        y = jnp.sin(y)
    return y[jnp.arange(len(x)), at], at + 1, dict(w=2 * p["w"], b=p["b"] ** 2)

def check(name, limit, got, want):
    far = worst(got, want)
    print(f"{name:34} largest relative difference {far:.1e}")
    assert far < limit, f"{name} differs from JAX"

## Run all checks with numbers of 64 or 32 bits.
def compare(wide):
    jax.config.update("jax_enable_x64", wide)
    print(f"{64 if wide else 32} bits on {jax.devices()[0]}")
    loose = 1 if wide else 1e8
    jax.config.update("jax_default_matmul_precision", "highest")  # JAX rounds f32 products on some GPUs otherwise
    arrays = lambda tree: jax.tree.map(jnp.asarray, tree)
    for file, loss, args, native in MODELS:
        ours = getattr(tensy.load(f"examples/{file}.tensy"), loss)
        inputs = tuple(arrays(args).values())
        check(f"{file}, value and gradient in jit", 2e-12 * loose, jax.jit(jax.value_and_grad(ours))(*inputs), jax.value_and_grad(native)(*inputs))

    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "mixed.tensy"
        file.write_text(PROGRAM)
        module = tensy.load(file)
        ours = lambda p, x: module.mixed(p, x, at, steps=3)
        rng = np.random.default_rng(0)
        p, x, at = arrays((dict(w=rng.normal(size=(2, 3)), b=rng.normal(size=3)), rng.normal(size=(5, 2)), rng.integers(0, 3, 5)))
        theirs = lambda p, x: mixed(p, x, at, 3)
        check("no inputs", 1e-9, module.none(), jnp.array([1.0, 2.0], jnp.float32))
        check("several results", 1e-13 * loose, ours(p, x), theirs(p, x))
        check("products in tf32", 1e-2, tensy.load(file, precision="bench/tf32.prec").mixed(p, x, at, steps=3), theirs(p, x))
        (y, i, q), pull = jax.vjp(ours, p, x)
        seeds = (jnp.cos(y), np.zeros(i.shape, jax.dtypes.float0), jax.tree.map(jnp.sin, q))
        check("the gradient of several results", 1e-13 * loose, pull(seeds), jax.vjp(theirs, p, x)[1](seeds))

        def train(f):
            step = lambda p, _: (lambda v, g: (jax.tree.map(lambda a, b: a - 0.1 * b, p, g), v))(*jax.value_and_grad(lambda p: (f(p, x)[0] ** 2).mean())(p))
            return jax.jit(lambda p: jax.lax.scan(step, p, length=20))(p)
        check("20 steps of training in scan", 1e-12 * loose, train(ours), train(theirs))

def main():
    compare(wide=True)
    compare(wide=False)

if __name__ == "__main__":
    main()
