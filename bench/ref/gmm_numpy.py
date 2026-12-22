"""NumPy mirror of gmm.md: EM for a diagonal Gaussian mixture."""
import numpy as np

ITERS = 10


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def lse(x):
    mx = x.max(-1)
    return mx + np.log(np.exp(x - mx[..., None]).sum(-1))


def lgauss(x, mu, va):              # x[n d], mu[k d] -> [n k]
    t = np.log(2 * np.pi * va)[None] + (x[:, None] - mu[None]) ** 2 / va[None]
    return -0.5 * t.sum(-1)


def estep(x, mu, va, pk):
    return softmax(np.log(pk) + lgauss(x, mu, va))


def loglik(x, mu, va, pk):
    return lse(np.log(pk) + lgauss(x, mu, va)).sum()


def em(x, m0, v0, p0):
    mu, va, pk = m0, v0, p0
    for _ in range(ITERS):
        r = estep(x, mu, va, pk)
        nk = r.sum(0)
        mu = r.T @ x / nk[:, None]
        va = np.einsum("nk,nkd->kd", r, (x[:, None] - mu[None]) ** 2) \
            / nk[:, None] + 1e-6
        pk = nk / len(x)
    return mu



# ---------------------------------------------------------------- tests
def CASES(r):
    x = np.concatenate([r.normal(-2, 0.5, (20, 2)), r.normal(2, 0.7, (20, 2))])
    m0, v0, p0 = r.normal(size=(2, 2)), np.ones((2, 2)), np.full(2, 0.5)
    return {"em": (x, m0, v0, p0), "loglik": (x, m0, v0, p0),
            "estep": (x, m0, v0, p0)}
