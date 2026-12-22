"""NumPy mirror of graph.md: np.add.at is the scatter-add."""
import numpy as np


def relu(x): return x * (x > 0)
def silu(x): return x / (1 + np.exp(-x))
def leaky(x): return np.where(x > 0, x, 0.2 * x)


def scatter(vals, ds, nv):
    out = np.zeros((nv,) + vals.shape[1:])
    np.add.at(out, ds, vals)
    return out


def gcn(x, sr, ds, w):
    nv = len(x)
    dg = 1 + scatter(np.ones(len(ds)), ds, nv)
    ag = scatter(x[sr] / np.sqrt(dg[sr] * dg[ds])[:, None], ds, nv)
    return relu((x / dg[:, None] + ag) @ w)


def gat(x, sr, ds, w, a1, a2):
    z = x @ w
    sc = leaky(z[ds] @ a1 + z[sr] @ a2)
    ex = np.exp(sc - sc.max())
    den = scatter(ex, ds, len(x))
    return scatter(ex[:, None] * z[sr], ds, len(x)) / den[:, None]


def emsg(h, p, sr, ds, w):
    hd = h[ds] @ w["we1"] + h[sr] @ w["we2"]
    d2 = ((p[ds] - p[sr]) ** 2).sum(-1)
    return silu(hd + d2[:, None] * w["wd"] + w["we"])


def egnnp(h, p, sr, ds, w):
    mx = emsg(h, p, sr, ds, w) @ w["wx"]
    return p + scatter((p[ds] - p[sr]) * mx[:, None], ds, len(p))


def egnnh(h, p, sr, ds, w):
    ag = scatter(emsg(h, p, sr, ds, w), ds, len(h))
    return h + silu(h @ w["wh1"] + ag @ w["wh2"] + w["wh"])



# ---------------------------------------------------------------- tests
def CASES(r):
    V, E, M, O, K = 6, 14, 4, 3, 3
    sr, ds = r.integers(0, V, E), r.integers(0, V, E)
    ds[:V] = np.arange(V)               # every node has an in-edge
    x = r.normal(size=(V, M))
    J = 5
    w = {"we1": r.normal(size=(M, J)), "we2": r.normal(size=(M, J)),
         "wh1": r.normal(size=(M, M)), "wh2": r.normal(size=(J, M))}
    w.update({k: r.normal(size=J) for k in ("wd", "we", "wx")})
    w["wh"] = r.normal(size=M)
    p = r.normal(size=(V, K))
    return {"gcn": (x, sr, ds, r.normal(size=(M, M))),
            "gat": (x, sr, ds, r.normal(size=(M, M)), r.normal(size=M),
                    r.normal(size=M)),
            "egnnp": (x, p, sr, ds, w), "egnnh": (x, p, sr, ds, w)}
