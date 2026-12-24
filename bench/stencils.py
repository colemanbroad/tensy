"""Check neighborhood operations and measure compiled JAX time and buffer sizes."""

import jax
import numpy as np

from diamond import ROOT, time_ms
from tensy.infer import analyze
from tensy.tojax import JaxCompiler


ENTRIES = """
plane(mask : [h w]bool, steps : int) = components_nd{(h w)}(mask, steps)
corr1(x[p], k[q]) = correlate_nd{(p) (q)}(x, k)
corr3(x[z h w], k[a b c]) = correlate_nd{(z h w) (a b c)}(x, k)
every_other(x[h w], k[u v]) = stride2d(x, k, 2)
"""


def components(ns):
    print("labels                  shape  steps    ms")
    for shape, steps, names in [((256, 256), 16, ("components2d", "plane")),
                                ((16, 16, 16), 48, ("components",))]:
        mask = np.random.default_rng(88).random(shape) > 0.35
        data = jax.device_put(mask)
        # A positive sentinel lets plain minimum ignore background and padding.
        sentinel = mask.size + 1
        labels = np.where(mask, np.arange(1, sentinel).reshape(shape), sentinel)
        for step in range(steps + 1):
            if step in (0, 1, 2, steps):
                for name in names:
                    run = jax.jit(ns[name], static_argnums=1).lower(data, step).compile()
                    np.testing.assert_array_equal(run(data), np.where(mask, labels, 0))
                    if step == steps:
                        ms = time_ms(lambda: run(data).block_until_ready(), 40)
                        print(f"{name:14} {str(shape):>14} {step:5} {ms:7.3f}")
            if step < steps:
                padded = np.pad(labels, 1, constant_values=sentinel)
                best = labels.copy()
                for axis in range(mask.ndim):
                    for shift in (-1, 1):
                        region = [slice(1, -1)] * mask.ndim
                        region[axis] = slice(1 + shift, 1 + shift + shape[axis])
                        np.minimum(best, padded[tuple(region)], out=best)
                labels = np.where(mask, best, sentinel)


def reference(x, k, step=1):
    # For even lengths Tensy places the extra padding on the low side.
    padding = [(n // 2, (n - 1) // 2) for n in k.shape] if step == 1 else "VALID"
    return jax.lax.conv_general_dilated(
        x[None, None], k[None, None], (step,) * x.ndim, padding)[0, 0]


def gradients(fn):
    return jax.grad(lambda x, k: (fn(x, k) ** 2).sum(), argnums=(0, 1))


def windows(ns):
    rng = np.random.default_rng(21)
    print("         input      kernel  step   fwd ms   grad ms    patch MiB   fwd tmp KiB   grad tmp MiB")
    for shape, kernels, name, step in [
        ((262144,), [(9,), (63,)], "corr1", 1),
        ((512, 512), [(3, 3), (4, 8), (5, 9), (15, 15)], "correlate2d", 1),
        ((512, 512), [(4, 8), (15, 15)], "every_other", 2),
        ((16, 128, 128), [(1, 3, 5), (3, 3, 3)], "corr3", 1),
    ]:
        fn = ns[name]
        for kernel in kernels:
            x, k = [jax.device_put(rng.integers(-1, 2, size=s).astype(np.float32))
                    for s in (shape, kernel)]
            forward = jax.jit(fn).lower(x, k).compile()
            backward = jax.jit(gradients(fn)).lower(x, k).compile()
            out = forward(x, k)
            np.testing.assert_array_equal(out, reference(x, k, step))
            # Use a small asymmetric region for the independent convolution
            # gradients, including kernels wider than the image.
            crop = x[tuple(slice(n if step == 1 else n + width) for n, width in zip((7, 11, 13), kernel))]
            actual = jax.jit(gradients(fn))(crop, k)
            expected = jax.jit(gradients(lambda a, b: reference(a, b, step)))(crop, k)
            for a, b in zip(actual, expected):
                np.testing.assert_array_equal(a, b)
            ms = time_ms(lambda: forward(x, k).block_until_ready(), 15)
            grad_ms = time_ms(lambda: jax.block_until_ready(backward(x, k)), 9)
            patch = out.nbytes * k.size / 2**20
            fwd = forward.memory_analysis().temp_size_in_bytes / 1024
            grad = backward.memory_analysis().temp_size_in_bytes / 2**20
            print(f"{str(shape):>14} {str(kernel):>11} {step:5} {ms:8.3f} {grad_ms:9.3f}"
                  f" {patch:12.1f} {fwd:13.2f} {grad:14.2f}", flush=True)


if __name__ == "__main__":
    files = [ROOT / "examples" / f"{name}.tensy" for name in ("components", "patches")]
    analysis = analyze([(str(p), p.read_text()) for p in files] + [("bench.tensy", ENTRIES)])
    assert not analysis.diags, analysis.diags
    module = JaxCompiler(analysis).load()
    print(jax.__version__, jax.devices()[0])
    components(module)
    windows(module)
