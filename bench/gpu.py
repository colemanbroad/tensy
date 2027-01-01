"""Time losses with their gradients on a GPU, next to hand-written JAX. Run on a machine with a GPU: python -m bench.gpu

One model at a time with its name, as in python -m bench.gpu gpt2. The last column is how far the gradient is from Tensy's in f32.
"""

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "python")
import tensy
from bench import native_jax
from bench.compare import gpt2, milliseconds, squared, unet, unetr

# The inputs of each loss, and the loss in JAX, also with attention as one call
MODELS = {
    "gpt2": (lambda: gpt2(b=8, pos=512, dim=768, h=12, f=3072, vo=8192, l=12), native_jax.gpt2_loss, native_jax.gpt2_fused),
    "unet": (lambda: unet(b=16, p=4096, ws=(64, 128, 256, 256, 256)), squared(native_jax.unet_lax), None),
    "unetr": (lambda: unetr(b=16, n=256, m=256, h=8, c=32, f=1024, s=32), squared(native_jax.unetr_lax), squared(native_jax.unetr_fused)),
}

## Compile a function of no arguments. Returns it, the seconds that took and the MiB it works in.
def built(f, args):
    start = time.perf_counter()
    run = jax.jit(f).lower(*args).compile()
    return lambda: run(*args), time.perf_counter() - start, run.memory_analysis().temp_size_in_bytes / 2**20

## Ask JAX for all bits of f32 in products and convolutions, as Tensy does. It rounds them on some GPUs otherwise.
def exact(f):
    def run(*args):
        with jax.default_matmul_precision("highest"):
            return f(*args)
    return run

## Round all numbers of a tree to bf16.
def rounded(tree):
    return jax.tree.map(lambda x: x.astype(jnp.bfloat16) if x.dtype == jnp.float32 else x, tree)

## Compute a loss in bf16, as is usual in JAX: weights and inputs are rounded first, and the targets keep 32 bits.
def half(f):
    return lambda *args: f(*rounded(args[:-1]), args[-1])

## The distance between two gradients, relative to the second.
def apart(got, want):
    norm = lambda tree: jnp.sqrt(sum((x**2).sum() for x in jax.tree.leaves(tree)))
    return float(norm(jax.tree.map(jnp.subtract, got, want)) / norm(want))

def main(names):
    jax.config.update("jax_enable_x64", False)
    print("on", jax.devices()[0].device_kind)
    for name in names or MODELS:
        args, native, fused = MODELS[name]
        args = tuple(jax.tree.map(lambda x: jnp.asarray(x, jnp.float32 if x.dtype == np.float64 else jnp.int32), args()).values())
        ours = lambda *plans: tensy.load(f"examples/{name}.tensy", *(f"bench/{plan}.plan" for plan in plans)).loss
        one_call = fused and tensy.fuses()
        fs = {"Tensy": ours(), "JAX": exact(native), "Tensy tf32": ours("tf32"), "JAX tf32": native,
              "Tensy bf16": ours("bf16", *["fused"] * bool(one_call)), "JAX bf16": half(fused if one_call else native)}
        runs = {k: built(jax.value_and_grad(f), args) for k, f in fs.items()}
        times = milliseconds(30, *(run for run, _, _ in runs.values()))
        want = runs["Tensy"][0]()[1]
        near = jax.jit(jax.value_and_grad(fs["Tensy"]))(jax.tree.map(lambda x: x.astype("f"), rounded(args[0])), *args[1:])
        print(f"{name}: with weights rounded to bf16 and all else in f32, the gradient is off by {apart(near[1], want):.1e}")
        for (k, (run, seconds, size)), t in zip(runs.items(), times):
            value, grad = run()
            print(f"{name:6} {k:11} run {t:8.2f} ms   compile {seconds:5.1f} s   memory {size:7.0f} MiB   loss {value:.6f}   error {apart(grad, want):.1e}", flush=True)

if __name__ == "__main__":
    main(sys.argv[1:])
