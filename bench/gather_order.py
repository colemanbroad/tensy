"""Compare consuming the child first with selecting ragged rows first."""
import jax
import jax.numpy as jnp
import numpy as np

from diamond import ROOT, time_ms
from tensy.tojax import translate_files


def main():
    ns = {}
    exec(translate_files([str(ROOT / "examples/dependent.tensy")]), ns)
    rng = np.random.default_rng(123)
    # &t requires a valid position in every input row.
    n = 2048
    lengths = rng.integers(1, 65, n, dtype=np.int32)
    x = jnp.asarray(rng.normal(size=(lengths.sum(), 32)), dtype=jnp.float32)
    last = rng.integers(0, lengths, dtype=np.int32)
    positions = np.cumsum(lengths) - lengths + last
    rows = ns["pack_rows"](lengths)
    print(jax.__version__, jax.devices()[0])
    print(f"pack_rows once {1000*time_ms(lambda: ns['pack_rows'](lengths), 30):.1f} us")
    print("picks   direct us   staged us   stage layout us")
    for m in (1, 32, 512, n, 4*n):
        pick = rng.integers(0, n, m, dtype=np.int32)

        def prepare():
            return ns["pack_selected_last"](dict(b=n, t=lengths, s=m), pick=pick)

        times = []
        for fn, args, kwargs in (
            ("selected_last_direct", (x, last, pick), dict(_rows=rows)),
            ("selected_last", (x, last), dict(_layout=prepare())),
        ):
            args, kwargs = jax.device_put((args, kwargs))
            run = jax.jit(ns[fn]).lower(*args, **kwargs).compile()
            actual = run(*args, **kwargs)
            np.testing.assert_array_equal(actual, x[positions[pick]])
            # Each output contributes once, including repeated picks.
            grad = jax.jit(jax.grad(lambda *xs, **kw: ns[fn](*xs, **kw).sum()))(*args, **kwargs)
            counts = np.bincount(positions[pick], minlength=x.shape[0])
            np.testing.assert_array_equal(grad, np.broadcast_to(counts[:, None], x.shape))
            times.append(1000*time_ms(lambda: run(*args, **kwargs).block_until_ready(), 100))
        print(f"{m:5d} {times[0]:11.1f} {times[1]:11.1f} {1000*time_ms(prepare, 30):17.1f}")


if __name__ == "__main__":
    main()
