"""Compare the packed scan with a handwritten JAX encoder and reverse its skips."""
import jax
import jax.numpy as jnp
import numpy as np

from diamond import ROOT, time_ms
from tensy.tojax import translate_files


def reference(x, weights):
    skips = []
    for w in weights:
        n = x.shape[1] // 2
        x = x[:, :2*n].reshape(x.shape[0], n, 2, x.shape[2]).max(axis=2) @ w
        skips.append(x.reshape(x.shape[0], -1).T)
    return jnp.concatenate(skips)


def main():
    ns = {}
    exec(translate_files([str(ROOT / "examples" / f"{name}.tensy")
                          for name in ("stdlib", "encoder", "pyramid")]), ns)
    rng = np.random.default_rng(42)
    x = jnp.asarray(rng.normal(size=(4, 513, 8)), dtype=jnp.float32)
    widths = [8, 16, 32, 64, 128]
    weights = tuple(jnp.asarray(rng.normal(size=(i, j)) / np.sqrt(i), dtype=x.dtype)
                    for i, j in zip(widths, widths[1:]))
    encode = jax.jit(ns["encoder"])
    flat, lengths = encode(x, weights)
    expected = jax.jit(reference)(x, weights)
    np.testing.assert_allclose(flat, expected, atol=1e-5)
    sizes = np.multiply(lengths["p"], lengths["c"])
    layout = ns["pack_decoder_skips"](lengths)
    reverse = jax.jit(jax.vmap(lambda col: ns["decoder_skips"](col, _layout=layout),
                               in_axes=1, out_axes=1))
    blocks = np.split(np.asarray(expected), np.cumsum(sizes)[:-1])
    np.testing.assert_allclose(reverse(flat), np.concatenate(blocks[::-1]), atol=1e-5)

    upstream = jnp.asarray(rng.normal(size=flat.shape), dtype=x.dtype)

    def backward(fn):
        grad = jax.grad(lambda a, w: jnp.sum(fn(a, w) * upstream), argnums=(0, 1))
        return jax.tree.leaves(jax.jit(grad)(x, weights))

    actual = backward(lambda a, w: ns["encoder"](a, w)[0])
    for dx, ref in zip(actual, backward(reference)):
        np.testing.assert_allclose(dx, ref, rtol=1e-4, atol=1e-4)

    print(jax.devices()[0], flat.shape, "levels", list(zip(np.asarray(lengths["p"]), np.asarray(lengths["c"]))))
    for label, fn in [("Tensy", lambda a, w: ns["encoder"](a, w)[0]), ("handwritten", reference)]:
        run = jax.jit(fn)
        print(f"{label}  {time_ms(lambda: run(x, weights).block_until_ready(), 100):.3f} ms")


if __name__ == "__main__":
    main()
