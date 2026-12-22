"""Compare JEM's structural loss before and after gathering the sampled tokens."""
import jax
import numpy as np

from diamond import ROOT, time_ms
from tensy.infer import analyze
from tensy.tojax import JaxCompiler

# Same objective, computing all projections and similarities before masking.
DENSE = """
dense(s[b gz gy gx dim], t[str b gz gy gx dim], noise[b gz gy gx], overlap[b gz gy gx], sh : [str]SHeadW)
    score = tokens(noise + 2 * (1 - overlap))
    valid = tokens(overlap) * (rank{tok}(score) < 256)
    pairs = pairmask{tok → tok tok'}(valid)
    u = l2norm{sdim}(shead(tokens(s), sh), 1e-6)
    v = l2norm{dim}(znorm{dim}(tokens(t), 1e-5), 1e-6)
    ss = gram{tok sdim → tok tok'}(u)
    tt = stopgrad(gram{tok dim → tok tok'}(v))
    per_layer = wmean{(b tok tok')}((ss - tt)^2, pairs)
    mean{str} per_layer
"""


def main():
    files = [(f, (ROOT / "examples" / f).read_text())
             for f in ("stdlib.tensy", "vit3d.tensy", "jem.tensy")]
    an = analyze(files + [("dense.tensy", DENSE)])
    assert not an.diags, an.diags
    ns = {}
    exec(JaxCompiler(an).compile(), ns)
    rng = np.random.default_rng(42)

    def rand(*shape):
        return rng.normal(0, .1, shape).astype(np.float32)

    layers, dim, hid = 2, 48, 96
    sh = dict(mlp=dict(ga=rand(layers, dim), ta=rand(layers, dim),
                       w1=rand(layers, dim, hid), b1=rand(layers, hid),
                       w2=rand(layers, hid, hid), b2=rand(layers, hid)),
              w3=rand(layers, hid, dim), b3=rand(layers, dim))
    print(jax.__version__, jax.devices()[0])
    print("tokens   dense ms  sampled ms    dense MiB  sampled MiB (compiled temporary storage)")
    for n in (6, 8, 12, 16):
        grid = (2, n, n, n)
        args = jax.device_put((rand(*grid, dim), rand(layers, *grid, dim),
                               rng.random(grid, dtype=np.float32), rng.random(grid) < .8, sh))
        values, times, sizes = [], [], []
        for name in ("dense", "structure"):
            run = jax.jit(ns[name]).lower(*args).compile()
            values.append(float(run(*args)))
            times.append(time_ms(lambda: run(*args).block_until_ready(), 11))
            sizes.append(run.memory_analysis().temp_size_in_bytes / 2**20)
        np.testing.assert_allclose(*values, rtol=1e-4, atol=1e-6)
        print(f"{n**3:6} {times[0]:10.3f} {times[1]:11.3f} {sizes[0]:12.2f} {sizes[1]:12.2f}")


if __name__ == "__main__":
    main()
