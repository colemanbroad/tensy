"""Time the generated input gradient of a batched 2D gather against dense equality."""
import jax
import jax.numpy as jnp
import numpy as np

from diamond import time_ms
from tensy.ad import differentiate_function
from tensy.infer import analyze
from tensy.tojax import JaxCompiler


def dense(x, pick, dy):
    b, h, w = x.shape
    offsets = pick[0] * w + pick[1]
    mask = offsets[..., None] == jnp.arange(h * w)
    return jnp.einsum("bs,bsp->bp", dy, mask).reshape(b, h, w)


def main():
    src = "loss(x[b h w], pick : [b s](&h, &w), dy[b s]) = sum{(b s)} dy * x[(h w)=pick]"
    files = [("loss.tensy", src)]
    grad = differentiate_function(files, "loss", "x")
    an = analyze(files + [("grad.tensy", grad)])
    assert not an.diags, an.diags
    ns = {}
    exec(JaxCompiler(an).compile(), ns)
    rng = np.random.default_rng(42)
    print(jax.__version__, jax.devices()[0])
    print("batch side picks   dense us   generated us")
    for b, n, s in [(4, 8, 16), (4, 32, 256), (4, 64, 1024)]:
        x = np.zeros((b, n, n), np.float32)
        pick = tuple(rng.integers(n, size=(b, s), dtype=np.int32) for _ in range(2))
        dy = rng.normal(size=(b, s)).astype(np.float32)
        expected = np.zeros_like(x)
        np.add.at(expected, (np.arange(b)[:, None], *pick), dy)
        args = jax.device_put((x, pick, dy))
        times = []
        for fn in (dense, ns["loss_grad_x"]):
            run = jax.jit(fn).lower(*args).compile()
            np.testing.assert_allclose(run(*args), expected, atol=1e-6)
            times.append(1000 * time_ms(lambda: run(*args).block_until_ready(), 30))
        print(f"{b:5} {n:4} {s:5} {times[0]:10.1f} {times[1]:14.1f}")


if __name__ == "__main__":
    main()
