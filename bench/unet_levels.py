"""Compare the stage-indexed U-Net against the four-level unrolled model."""
import jax
import jax.numpy as jnp
import numpy as np

from diamond import ROOT, time_ms
from tensy.tojax import translate_files
from tests.test_tojax import make_unet_weights, stage_weights


def main():
    ns = {}
    exec(translate_files([str(ROOT / "examples" / f"{name}.tensy")
                          for name in ("stdlib", "unet", "unet_levels")]), ns)
    rng = np.random.default_rng(42)
    weights = make_unet_weights(rng, c=4, ws=(16, 32, 64, 64, 128), k=4)
    x, w, dy = jax.device_put(jax.tree.map(
        lambda v: v.astype(np.float32),
        (rng.normal(size=(4, 512, 4)), weights, rng.normal(size=(4, 512, 4)))))
    print(jax.devices()[0], x.shape, x.dtype)

    for name, fn, params in [("unrolled", ns["unet"], w),
                             ("stages", ns["unet_levels"], stage_weights(w))]:
        run = jax.jit(fn).lower(x, params).compile()
        def loss(x, w, dy):
            return jnp.sum(fn(x, w) * dy)
        grad = jax.jit(jax.grad(loss, argnums=(0, 1))).lower(x, params, dy).compile()
        y = run(x, params)
        dx, dw = grad(x, params, dy)
        if name == "unrolled":
            reference = y, dx, stage_weights(dw)
        else:
            actual = y, dx, dw
            assert jax.tree.structure(reference) == jax.tree.structure(actual)
            for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(reference)):
                np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5, equal_nan=False)
            print(f"matched output, input gradient and {len(jax.tree.leaves(dw))} weight gradients")
        forward = time_ms(lambda: run(x, params).block_until_ready(), 50)
        backward = time_ms(lambda: jax.block_until_ready(grad(x, params, dy)), 30)
        print(f"{name:8} forward {forward:.3f} ms  gradient {backward:.3f} ms")


if __name__ == "__main__":
    main()
