"""U-Net in NumPy, mirroring unet.md function by function.

Every Tensy function has a NumPy function of the same name, with the
same arguments in the same order and the same helper lines. Only basic
array operations are used: einsum, arange, indexing, where and the
reductions. There's no np.pad, no strided slicing and no library
convolution.

Where Tensy binds an axis at the call site, NumPy fixes a layout:
the spatial axis is second to last, channels are last, and anything
in front (the batch) rides along in `...`. Where a Tensy call names
the axis it works over (norm over (b p), concat along channels),
the NumPy call passes `axis=`. Records are dicts.

Like the translation, this is 1D: one spatial axis.
"""
import numpy as np


def relu(x):
    return x * (x > 0)


def norm(x, axis):
    mu = x.mean(axis, keepdims=True)
    return (x - mu) / np.sqrt(((x - mu)**2).mean(axis, keepdims=True) + 1e-5)


def bnrelu(x, g, sh):               # x[b p d]
    return relu(g * norm(x, axis=(0, 1)) + sh)


def conv(x, w):                     # x[... p c] w[u c d], no bias
    r = (len(w) - 1) // 2
    i = np.arange(x.shape[-2])[:, None] + np.arange(len(w)) - r
    ok = (0 <= i) & (i < x.shape[-2])
    xi = x[..., np.clip(i, 0, x.shape[-2] - 1), :]
    return np.einsum("pu,...puc,ucd->...pd", ok, xi, w)


def maxpool(y):                     # y[... i c] -> z[... o c]
    o = np.arange(y.shape[-2] // 2)
    return y[..., 2 * o[:, None] + np.arange(2), :].max(-2)


def upconv(x, w, bs):               # 2x, stride 2
    q = np.arange(x.shape[-2] * 2)
    return np.einsum("...qc,qcd->...qd", x[..., q // 2, :], w[q % 2]) + bs


def concat(x, y, axis):
    return np.concatenate([x, y], axis)


# ---- model

def dconv(x, k):
    return bnrelu(conv(bnrelu(conv(x, k["wa"]), k["ga"], k["sa"]), k["wb"]),
                  k["gb"], k["sb"])


def down(x, k):
    return dconv(maxpool(x), k)


def up(x, s, k):                    # x from below, s the skip
    t = upconv(x, k["wt"], k["bt"])
    return dconv(concat(s, t, axis=-1), k["k"])


def unet(x, w):
    x1 = dconv(x, w["inc"])
    x2 = down(x1, w["d1"])
    x3 = down(x2, w["d2"])
    x4 = down(x3, w["d3"])
    x5 = down(x4, w["d4"])
    t = up(up(up(up(x5, x4, w["u1"]), x3, w["u2"]), x2, w["u3"]), x1, w["u4"])
    return t @ w["wo"] + w["bo"]
