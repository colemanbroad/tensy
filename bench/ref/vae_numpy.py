"""NumPy mirror of vae.md."""
import numpy as np


def relu(x): return x * (x > 0)
def sigmoid(x): return 1 / (1 + np.exp(-x))
def softplus(x): return np.where(x > 0, x, 0) + np.log(1 + np.exp(-np.abs(x)))


def decode(z, w):
    return relu(z @ w["wd"] + w["bd"]) @ w["wo"] + w["bo"]


def vae(x, ep, w):
    hh = relu(x @ w["we"] + w["be"])
    mu = hh @ w["wm"] + w["bm"]
    lv = hh @ w["wv"] + w["bv"]
    lg = decode(mu + np.exp(0.5 * lv) * ep, w)
    rc = (softplus(lg) - x * lg).sum(-1)
    return rc - 0.5 * (1 + lv - mu ** 2 - np.exp(lv)).sum(-1)


def vaeloss(x, ep, w):
    return vae(x, ep, w).mean()


def sample(z, w):
    return sigmoid(decode(z, w))



# ---------------------------------------------------------------- tests
def CASES(r):
    P, K, Q, B = 8, 5, 3, 4

    def n(*s):
        return r.normal(0, 0.5, s)
    w = {"we": n(P, K), "be": n(K), "wm": n(K, Q), "wv": n(K, Q),
         "bm": n(Q), "bv": n(Q), "wd": n(Q, K), "bd": n(K), "wo": n(K, P),
         "bo": n(P)}
    x = (r.random((B, P)) > 0.5).astype(float)
    return {"vaeloss": (x, r.normal(size=(B, Q)), w),
            "sample": (r.normal(size=(B, Q)), w)}
