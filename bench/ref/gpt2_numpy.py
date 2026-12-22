"""GPT-2 in NumPy, mirroring gpt2.md function by function.

Run it to check the hand-written backward pass against finite differences
and to train a tiny model for a few steps:

    python bench/gpt2/gpt2_numpy.py

Each Tensy function has a NumPy function of the same name. Axis names in
the einsum strings are the Tensy index names. Tensy gets the backward pass
from grad(gptloss); here every *_bwd function is written by hand, as in
llm.c's train_gpt2.c.
"""
import numpy as np

lr, d1, d2, wd = 1e-4, 0.9, 0.999, 0.0
K = np.sqrt(2 / np.pi)


# ------------------------------------------------- shared pieces

def softmax(z):                             # over the last axis
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def lse(z):                                 # over the last axis
    mx = z.max(-1, keepdims=True)
    return (mx + np.log(np.exp(z - mx).sum(-1, keepdims=True)))[..., 0]


def attn(q, k, v, mk):                      # q[h t d] k[h s d] v[h s e]
    z = np.where(mk, np.einsum("htd,hsd->hts", q, k) / np.sqrt(q.shape[-1]),
                 -np.inf)
    a = softmax(z)
    return np.einsum("hts,hse->hte", a, v), a


def attn_bwd(q, k, v, a, do):
    dv = np.einsum("hts,hte->hse", a, do)
    da = np.einsum("hte,hse->hts", do, v)
    dz = a * (da - (da * a).sum(-1, keepdims=True)) / np.sqrt(q.shape[-1])
    return (np.einsum("hts,hsd->htd", dz, k),
            np.einsum("hts,htd->hsd", dz, q), dv)


def xent(z, y):                             # z[n v], y[n]
    return lse(z) - z[np.arange(len(y)), y]


# ---- model

def gelutanh(x):
    return 0.5 * x * (1 + np.tanh(K * (x + 0.044715 * x**3)))


def gelutanh_bwd(x, dy):
    t = np.tanh(K * (x + 0.044715 * x**3))
    return dy * (0.5 * (1 + t) +
                 0.5 * x * (1 - t**2) * K * (1 + 3 * 0.044715 * x**2))


def layernorm(x, g, sh):                    # over the last axis, m
    mu = x.mean(-1, keepdims=True)
    rs = 1 / np.sqrt(((x - mu)**2).mean(-1, keepdims=True) + 1e-5)
    xh = (x - mu) * rs
    return g * xh + sh, (xh, rs, g)


def layernorm_bwd(cache, dy):
    xh, rs, g = cache
    dxh = dy * g
    dx = rs * (dxh - dxh.mean(-1, keepdims=True)
               - xh * (dxh * xh).mean(-1, keepdims=True))
    return dx, (dy * xh).sum(0), dy.sum(0)


def gptattn(x, w, bw, u, bu):
    z = np.einsum("nm,jmhc->jnhc", x, w) + bw[:, None]   # q, k and v
    q, k, v = (z[i].transpose(1, 0, 2) for i in range(3))
    n = x.shape[0]
    mk = np.tril(np.ones((n, n), bool))                  # n' ≤ n
    o, a = attn(q, k, v, mk)
    return np.einsum("hnc,hcm->nm", o, u) + bu, (x, w, z, q, k, v, a, o, u)


def gptattn_bwd(cache, dy):
    x, w, z, q, k, v, a, o, u = cache
    do = np.einsum("nm,hcm->hnc", dy, u)
    dq, dk, dv = attn_bwd(q, k, v, a, do)
    dz = np.stack([d.transpose(1, 0, 2) for d in (dq, dk, dv)])
    return (np.einsum("jnhc,jmhc->nm", dz, w),
            np.einsum("nm,jnhc->jmhc", x, dz), dz.sum(1),
            np.einsum("hnc,nm->hcm", o, dy), dy.sum(0))


def gptmlp(x, wa, ba, wb, bb):
    a = x @ wa + ba
    h = gelutanh(a)
    return h @ wb + bb, (x, a, h, wa, wb)


def gptmlp_bwd(cache, dy):
    x, a, h, wa, wb = cache
    da = gelutanh_bwd(a, dy @ wb.T)
    return da @ wa.T, x.T @ da, da.sum(0), h.T @ dy, dy.sum(0)


BLOCK = ("ga", "sa", "gb", "sb", "w", "bw", "u", "bu",
         "wa", "ba", "wb", "bb")


def gptblock(x, p):
    n1, c1 = layernorm(x, p["ga"], p["sa"])
    at, c2 = gptattn(n1, p["w"], p["bw"], p["u"], p["bu"])
    r = x + at
    n2, c3 = layernorm(r, p["gb"], p["sb"])
    ml, c4 = gptmlp(n2, p["wa"], p["ba"], p["wb"], p["bb"])
    return r + ml, (c1, c2, c3, c4)


def gptblock_bwd(cache, dy):
    c1, c2, c3, c4 = cache
    g = {}
    dn2, g["wa"], g["ba"], g["wb"], g["bb"] = gptmlp_bwd(c4, dy)
    dr, g["gb"], g["sb"] = layernorm_bwd(c3, dn2)
    dr = dr + dy
    dn1, g["w"], g["bw"], g["u"], g["bu"] = gptattn_bwd(c2, dr)
    dx, g["ga"], g["sa"] = layernorm_bwd(c1, dn1)
    return dx + dr, g


def gpt2(tk, p):                            # tk[n] -> logits[n v]
    x = p["we"][tk] + p["wp"][:len(tk)]
    caches = []
    for l in range(p["w"].shape[0]):        # one block per layer
        x, c = gptblock(x, {k: p[k][l] for k in BLOCK})
        caches.append(c)
    xf, cf = layernorm(x, p["gf"], p["sf"])
    return xf @ p["we"].T, (tk, caches, xf, cf)


def gpt2_bwd(p, cache, dz):
    tk, caches, xf, cf = cache
    g = {k: np.zeros_like(v) for k, v in p.items()}
    g["we"] += dz.T @ xf                    # the tied output layer
    dx, g["gf"], g["sf"] = layernorm_bwd(cf, dz @ p["we"])
    for l in reversed(range(len(caches))):
        dx, gl = gptblock_bwd(caches[l], dx)
        for k in BLOCK:
            g[k][l] += gl[k]
    np.add.at(g["we"], tk, dx)              # scatter-add over the preimage
    g["wp"][:len(tk)] += dx
    return g


def gptloss(p, tk, y):                      # mean over b n
    B, N = tk.shape
    loss, g = 0.0, {k: np.zeros_like(v) for k, v in p.items()}
    for b in range(B):                      # Tensy maps over b
        z, c = gpt2(tk[b], p)
        loss += xent(z, y[b]).sum() / (B * N)
        dz = softmax(z)
        dz[np.arange(N), y[b]] -= 1
        for k, v in gpt2_bwd(p, c, dz / (B * N)).items():
            g[k] += v
    return loss, g


def gpttrain(p0, tk, y):                    # tk[s b n], y[s b n]
    p = {k: v.copy() for k, v in p0.items()}
    mu = {k: np.zeros_like(v) for k, v in p.items()}
    nu = {k: np.zeros_like(v) for k, v in p.items()}
    losses = []
    for s in range(tk.shape[0]):
        loss, g = gptloss(p, tk[s], y[s])
        losses.append(loss)
        for k in p:
            mu[k] = d1 * mu[k] + (1 - d1) * g[k]
            nu[k] = d2 * nu[k] + (1 - d2) * g[k]**2
            mh = mu[k] / (1 - d1**(s + 1))
            vh = nu[k] / (1 - d2**(s + 1))
            p[k] = p[k] - lr * (mh / (np.sqrt(vh) + 1e-8) + wd * p[k])
    return p, losses


# ---------------------------------------------------------------- tests

def init(V=11, N=6, M=8, H=2, C=4, F=32, L=2, seed=0):
    r = np.random.default_rng(seed)

    def nr(*s):
        return r.normal(0, 0.2, s)
    return {"we": nr(V, M), "wp": nr(N, M),
            "gf": 1 + nr(M), "sf": nr(M),
            "ga": 1 + nr(L, M), "sa": nr(L, M),
            "gb": 1 + nr(L, M), "sb": nr(L, M),
            "w": nr(L, 3, M, H, C), "bw": nr(L, 3, H, C),
            "u": nr(L, H, C, M), "bu": nr(L, M),
            "wa": nr(L, M, F), "ba": nr(L, F),
            "wb": nr(L, F, M), "bb": nr(L, M)}


def grad_check():
    p = init()
    r = np.random.default_rng(1)
    tk = r.integers(0, 11, (2, 6))
    y = r.integers(0, 11, (2, 6))
    _, g = gptloss(p, tk, y)
    worst = 0.0
    for k in p:
        for idx in [tuple(r.integers(0, d) for d in p[k].shape)
                    for _ in range(4)]:
            old, e = p[k][idx], 1e-5
            p[k][idx] = old + e
            up, _ = gptloss(p, tk, y)
            p[k][idx] = old - e
            dn, _ = gptloss(p, tk, y)
            p[k][idx] = old
            fd = (up - dn) / (2 * e)
            worst = max(worst, abs(fd - g[k][idx]) / max(1e-8, abs(fd) +
                                                         abs(g[k][idx])))
    return worst


if __name__ == "__main__":
    print(f"gradient check, worst relative error: {grad_check():.2e}")
    p = init()
    r = np.random.default_rng(2)
    tk = r.integers(0, 11, (1, 4, 6)).repeat(20, 0)    # one batch, 20 steps
    y = np.roll(tk, -1, axis=2)
    lr = 1e-2                                        # big enough to see
    _, losses = gpttrain(p, tk, y)
    print("loss by step:", " ".join(f"{x:.3f}" for x in losses[::4]),
          f"... {losses[-1]:.3f}")
