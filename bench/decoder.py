"""Check a single compiled encoder–decoder against a dense JAX loop."""
import jax
import jax.numpy as jnp
import numpy as np

from diamond import ROOT, time_ms
from tensy.tojax import translate_files


def reference(x, down, up):
    skips = []
    for w in down:
        skips.append(x)
        n = x.shape[1] // 2
        x = x[:, :2*n].reshape(x.shape[0], n, 2, x.shape[2]).max(axis=2) @ w
    for skip, w in reversed(list(zip(skips, up))):
        x = jnp.repeat(x, 2, axis=1)
        if skip.shape[1] != x.shape[1]:
            x = jnp.pad(x, ((0, 0), (0, 1), (0, 0)))
        x = jnp.concatenate([skip, x], axis=2) @ w
    return x


def main():
    ns = {}
    exec(translate_files([str(ROOT / "examples" / f"{name}.tensy")
                          for name in ("stdlib", "encoder", "decoder")]), ns)
    rng = np.random.default_rng(49)

    def matrix(n, m):
        return jnp.asarray(rng.normal(size=(n, m)) / np.sqrt(n), dtype=jnp.float32)

    widths = [8, 16, 32, 64, 128]
    down = tuple(matrix(i, j) for i, j in zip(widths, widths[1:]))
    up = tuple(matrix(i + j, i) for i, j in zip(widths, widths[1:]))
    print(jax.devices()[0])
    for width in (512, 527):
        x = jnp.asarray(rng.normal(size=(4, width, widths[0])), dtype=jnp.float32)
        args = (x, down, up)
        upstream = jnp.asarray(rng.normal(size=x.shape), dtype=x.dtype)
        outputs = []
        for name, fn in [("Tensy", ns["mini_unet"]), ("handwritten", reference)]:
            lowered = jax.jit(fn).lower(*args)
            if name == "Tensy":
                # Only the skip-channel joins should survive tracing.
                joins = [line for line in lowered.as_text().splitlines() if "stablehlo.concatenate" in line]
                assert len(joins) == len(down) and all("dim = 2" in line for line in joins), joins
            run = lowered.compile()
            loss = lambda a, d, u: jnp.sum(fn(a, d, u) * upstream)
            grads = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(*args)
            outputs.append((run(*args), grads))
            ms = time_ms(lambda: run(*args).block_until_ready(), 100)
            print(f"{width}  {name:12}  {ms:.3f} ms")
        assert jax.tree.structure(outputs[0]) == jax.tree.structure(outputs[1])
        for actual, expected in zip(*map(jax.tree.leaves, outputs)):
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    main()
