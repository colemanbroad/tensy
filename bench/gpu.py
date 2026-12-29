"""Time losses with their gradients on a GPU, next to hand-written JAX. Run on a machine with a GPU: python -m bench.gpu"""

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "python")
import tensy
from bench import native_jax
from bench.compare import gpt2, milliseconds, squared, unet, unetr

MODELS = {
    "gpt2": ("loss", lambda: gpt2(b=8, pos=512, dim=768, h=12, f=3072, vo=8192, l=12), {"JAX": native_jax.gpt2_loss}),
    "unet": ("loss", lambda: unet(b=16, p=4096, ws=(64, 128, 256, 256, 256)),
             {"JAX conv": squared(native_jax.unet_lax), "JAX einsum": squared(native_jax.unet_einsum)}),
    "unetr": ("loss", lambda: unetr(b=16, n=256, m=256, h=8, c=32, f=1024, s=32),
              {"JAX conv": squared(native_jax.unetr_lax), "JAX einsum": squared(native_jax.unetr_einsum)}),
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

## The value and gradient with convolutions as products of matrices, as on a CPU.
def for_cpu(file, loss):
    def run(*args):
        inputs = dict(zip(getattr(tensy.load(file), loss).types, args))
        arrays = tensy.flat(inputs)
        program = tensy.Program(file, loss, [(k, x.shape) for k, x in arrays.items()], "--i32", "--split")
        outs = program(arrays)
        grads = program.backward(arrays | outs | {"ct.out": jnp.ones(())})
        return outs["out"], [grads[f"grad.{k}"] for k in arrays if k.startswith(next(iter(inputs)) + ".")]
    return run

def main():
    jax.config.update("jax_enable_x64", False)
    print("on", jax.devices()[0].device_kind)
    for name, (loss, args, natives) in MODELS.items():
        args = tuple(jax.tree.map(lambda x: jnp.asarray(x, jnp.float32 if x.dtype == np.float64 else jnp.int32), args()).values())
        file = f"examples/{name}.tensy"
        ours = {"Tensy": tensy.load(file), "Tensy tf32": tensy.load(file, precision="bench/tf32.prec")}
        fs = {k: jax.value_and_grad(getattr(module, loss)) for k, module in ours.items()} | {"Tensy for CPUs": for_cpu(file, loss)}
        for k, f in natives.items():
            fs |= {k: exact(jax.value_and_grad(f)), f"{k} tf32": jax.value_and_grad(f)}
        runs = {k: built(f, args) for k, f in fs.items()}
        times = milliseconds(30, *(run for run, _, _ in runs.values()))
        values = {k: float(run()[0]) for k, (run, _, _) in runs.items()}
        for (k, (_, seconds, size)), t in zip(runs.items(), times):
            print(f"{name:6} {k:15} run {t:8.2f} ms   compile {seconds:5.1f} s   memory {size:7.0f} MiB   loss {values[k]:.6f}")

if __name__ == "__main__":
    main()
