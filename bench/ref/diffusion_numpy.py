"""NumPy mirror of diffusion.md (DDPM)."""
import numpy as np

b1, b2 = 1e-4, 0.02


def silu(x): return x / (1 + np.exp(-x))


def beta(x):
    t = np.arange(len(x))
    return b1 + (b2 - b1) * t / (len(x) - 1)


def abar(be):
    return np.cumprod(1 - be)


def temb(tv, om):
    return np.stack([np.sin(tv * om), np.cos(tv * om)])


def eps(x, tv, w):
    hd = silu(x @ w["w1"] + np.einsum("jf,jfk->k", temb(tv, w["om"]), w["wt"])
              + w["c1"])
    return hd @ w["w2"] + w["c2"]


def dloss(x0, ep, tt, ab, w):
    at = ab[tt][:, None]
    xt = np.sqrt(at) * x0 + np.sqrt(1 - at) * ep
    e = np.stack([eps(xt[i], tt[i], w) for i in range(len(tt))])
    return ((e - ep) ** 2).mean()


def sample(xT, z, be, w):
    ab = abar(be)
    x = xT
    S = len(z)
    for s in range(S):
        tv = S - 1 - s
        e = np.stack([eps(xb, tv, w) for xb in x])
        x = (x - be[tv] / np.sqrt(1 - ab[tv]) * e) / np.sqrt(1 - be[tv]) \
            + (np.sqrt(be[tv]) * z[s] if tv > 0 else 0)
    return x



# ---------------------------------------------------------------- tests
def CASES(r):
    D, K, F, T, B = 3, 6, 4, 8, 5

    def n(*s):
        return r.normal(0, 0.5, s)
    w = {"w1": n(D, K), "wt": n(2, F, K), "c1": n(K), "w2": n(K, D),
         "c2": n(D), "om": r.random(F)}
    be = beta(np.zeros(T))
    return {"beta": (np.zeros(T),), "abar": (be,),
            "dloss": (n(B, D), r.normal(size=(B, D)), r.integers(0, T, B),
                      abar(be), w),
            "sample": (r.normal(size=(B, D)), r.normal(size=(T, B, D)), be,
                       w)}
