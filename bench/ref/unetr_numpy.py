"""UNETR in NumPy, mirroring unetr.md function by function.

Every Tensy function has a NumPy function of the same name, with the
same arguments in the same order and the same helper lines. Only basic
array operations are used: einsum, arange, indexing, where and the
reductions. There's no np.pad, no strided slicing and no library
convolution or attention.

Where Tensy binds an axis at the call site, NumPy fixes a layout:
the spatial axis (or token axis) is second to last, channels are last,
and anything in front rides along in `...`. Where a Tensy call names
the axis it works over (norm_p, concat along channels), the NumPy call
passes `axis=`. Records are dicts; a record over layers, VitBlockW
bl[l], is a dict of arrays with l in front.

Like the translation, this is 1D: one spatial axis.
"""
import math

import numpy as np

erf = np.vectorize(math.erf)


def lrelu(x):
    return np.where(x > 0, x, 0.01 * x)


def gelu(x):
    return 0.5 * x * (1 + erf(x / np.sqrt(2)))


def softmax(x):                     # over the last axis
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def norm(x, axis):
    mu = x.mean(axis, keepdims=True)
    return (x - mu) / np.sqrt(((x - mu)**2).mean(axis, keepdims=True) + 1e-5)


def layernorm(x, g, sh):
    return g * norm(x, axis=-1) + sh


def attn(q, k, v):                  # q[... t d] k[... s d] v[... s e]
    a = softmax(np.einsum("...td,...sd->...ts", q, k) / np.sqrt(q.shape[-1]))
    return np.einsum("...ts,...se->...te", a, v)


def conv(x, w):                     # x[... p c] w[u c d], no bias
    r = (len(w) - 1) // 2
    i = np.arange(x.shape[-2])[:, None] + np.arange(len(w)) - r
    ok = (0 <= i) & (i < x.shape[-2])
    xi = x[..., np.clip(i, 0, x.shape[-2] - 1), :]
    return np.einsum("pu,...puc,ucd->...pd", ok, xi, w)


def upconv(x, w):                   # 2x, stride 2, no bias
    q = np.arange(x.shape[-2] * 2)
    return np.einsum("...qc,qcd->...qd", x[..., q // 2, :], w[q % 2])


def patchify(x, w, bs):             # 16-wide patches, stride 16
    i = 16 * np.arange(x.shape[-2] // 16)[:, None] + np.arange(16)
    return np.einsum("...grc,rcm->...gm", x[..., i, :], w) + bs


def concat(x, y, axis):
    return np.concatenate([x, y], axis)


# ---- model

def vitattn(x, w, u, bu):           # x[... n m] w[j m h c]
    q, k, v = np.einsum("...nm,jmhc->j...hnc", x, w)
    return np.einsum("...hnc,hcm->...nm", attn(q, k, v), u) + bu


def vitmlp(x, wa, ba, wb, bb):
    return gelu(x @ wa + ba) @ wb + bb


def vitblock(x, k):
    r = x + vitattn(layernorm(x, k["ga"], k["sa"]), k["w"], k["u"], k["bu"])
    return r + vitmlp(layernorm(r, k["gb"], k["sb"]),
                      k["wa"], k["ba"], k["wb"], k["bb"])


def vit(x, w):                      # every block's output: [l b n m]
    e = patchify(x, w["we"], w["be"]) + w["pe"]
    xl = []
    for l in range(len(w["bl"]["ga"])):
        xp = e if l == 0 else xl[l - 1]
        xl.append(vitblock(xp, {n: a[l] for n, a in w["bl"].items()}))
    return np.stack(xl)


def res(x, k):
    y1 = lrelu(norm(conv(x, k["wa"]), axis=-2))
    return lrelu(x + norm(conv(y1, k["wb"]), axis=-2))


def resp(x, k):
    y1 = lrelu(norm(conv(x, k["wa"]), axis=-2))
    return lrelu(norm(x @ k["wp"], axis=-2) + norm(conv(y1, k["wb"]), axis=-2))


def step(x, k):
    return res(upconv(x, k["wt"]), k["k"])


def up(x, s, k):                    # x from below, s the skip
    t = upconv(x, k["wt"])
    return resp(concat(t, s, axis=-1), k["k"])


def unetr(x, w):
    z = vit(x, w["vt"])
    e1 = resp(x, w["e1"])
    e2 = step(step(upconv(z[3], w["t2"]), w["s2a"]), w["s2b"])
    e3 = step(upconv(z[6], w["t3"]), w["s3"])
    e4 = upconv(z[9], w["t4"])
    zf = layernorm(z[-1], w["vt"]["gf"], w["vt"]["sf"])
    t = up(up(up(up(zf, e4, w["u5"]), e3, w["u4"]), e2, w["u3"]), e1, w["u2"])
    return t @ w["wo"] + w["bo"]
