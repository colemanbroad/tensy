"""Compare reusable and data-dependent layouts with real JAX."""
import jax
import jax.numpy as jnp
import numpy as np

from diamond import ROOT, time_ms
from tensy.tojax import translate_files


def main():
    ns = {}
    exec(translate_files([str(ROOT / "examples/pyramid.tensy")]), ns)
    lengths = dict(l=5, p=[1024, 512, 256, 128, 64], c=[16, 32, 64, 128, 128])
    sizes = np.multiply(lengths["p"], lengths["c"])
    levels = [np.full(n, i + 1, np.float32) for i, n in enumerate(sizes)]
    x = jax.device_put(np.concatenate(levels))
    print(jax.devices()[0], len(x), "input values")
    for name in ("decoder_skips", "bottleneck", "route_levels"):
        kernel = jax.jit(ns[name])
        pack = ns["pack_" + name]
        dynamic = name == "route_levels"
        patterns = [(x, [4, 3, 2, 1, 0] if name == "decoder_skips" else [4])]
        if dynamic:
            patterns = [(x, list(range(5))), (-x, [0] * 5)]
        for data, ids in patterns:
            def prepare():
                return pack(lengths, x=data) if dynamic else pack(lengths)

            layout = jax.device_put(prepare())
            expected = np.concatenate([levels[i] for i in ids])
            if data is not x:
                expected = -expected
            actual = kernel(data, _layout=layout)
            np.testing.assert_array_equal(actual, expected)
            # Differentiate the gather with the discrete routing held fixed.
            grad = jax.grad(lambda z: jnp.sum(kernel(z, _layout=layout)))
            np.testing.assert_array_equal(grad(data), np.repeat(np.bincount(ids, minlength=5), sizes))
            setup = time_ms(prepare, 30)
            gather = time_ms(lambda: kernel(data, _layout=layout).block_until_ready(), 100)
            print(f"{name:14} {len(actual):6} values  prepare {setup:.3f} ms  gather {gather:.3f} ms")
            if dynamic:
                def run():
                    return ns["run_route_levels"](data, _lengths=lengths)[0].block_until_ready()

                np.testing.assert_array_equal(run(), expected)
                print(f"  staged end to end {time_ms(run, 30):.3f} ms")


if __name__ == "__main__":
    main()
