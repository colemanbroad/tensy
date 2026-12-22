"""GPT-2 in PyTorch, mirroring gpt2.md function by function.

Each Tensy function has a PyTorch function of the same name, and einsum
strings use the Tensy index names. Tensy's automatic mapping over b is
torch.vmap; its grad(gptloss) is torch.autograd.grad.

    python bench/gpt2/gpt2_torch.py     # cross-check against gpt2_numpy.py
"""
import math

import torch

lr, d1, d2, wd = 1e-4, 0.9, 0.999, 0.0


# -------------------------------------------------------------- library

def gelutanh(x):
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) *
                                     (x + 0.044715 * x**3)))


def layernorm(x, g, sh):                    # over the last axis, m
    mu = x.mean(-1, keepdim=True)
    va = ((x - mu)**2).mean(-1, keepdim=True)
    return g * (x - mu) / torch.sqrt(va + 1e-5) + sh


def attn(q, k, v, mk):                      # q[h t d] k[h s d] v[h s e]
    z = torch.einsum("htd,hsd->hts", q, k) / math.sqrt(q.shape[-1])
    a = torch.softmax(z.masked_fill(~mk, -math.inf), -1)
    return torch.einsum("hts,hse->hte", a, v)


def xent(z, y):                             # z[n v], y[n]
    return torch.logsumexp(z, -1) - z.gather(-1, y[..., None])[..., 0]


def gptattn(x, w, bw, u, bu):
    z = torch.einsum("nm,jmhc->jhnc", x, w) + bw[:, :, None]  # q, k and v
    n = x.shape[0]
    mk = torch.ones(n, n, dtype=torch.bool).tril()           # n' ≤ n
    o = attn(z[0], z[1], z[2], mk)
    return torch.einsum("hnc,hcm->nm", o, u) + bu


def gptmlp(x, wa, ba, wb, bb):
    return gelutanh(x @ wa + ba) @ wb + bb


# ---------------------------------------------------------------- model

BLOCK = ("ga", "sa", "gb", "sb", "w", "bw", "u", "bu",
         "wa", "ba", "wb", "bb")


def gptblock(x, p):
    r = x + gptattn(layernorm(x, p["ga"], p["sa"]),
                    p["w"], p["bw"], p["u"], p["bu"])
    return r + gptmlp(layernorm(r, p["gb"], p["sb"]),
                      p["wa"], p["ba"], p["wb"], p["bb"])


def gpt2(tk, p):                            # tk[n] -> logits[n v]
    x = p["we"][tk] + p["wp"][:tk.shape[0]]
    for l in range(p["w"].shape[0]):        # xl[l] from xl[l-1]
        x = gptblock(x, {k: p[k][l] for k in BLOCK})
    return layernorm(x, p["gf"], p["sf"]) @ p["we"].T


def gptloss(p, tk, y):                      # tk[b n], y[b n]
    z = torch.vmap(gpt2, in_dims=(0, None))(tk, p)   # maps over b
    return xent(z, y).mean()


def gpttrain(p0, tk, y):                    # tk[s b n], y[s b n]
    p = {k: v.clone().requires_grad_() for k, v in p0.items()}
    mu = {k: torch.zeros_like(v) for k, v in p.items()}
    nu = {k: torch.zeros_like(v) for k, v in p.items()}
    losses = []
    for s in range(tk.shape[0]):
        loss = gptloss(p, tk[s], y[s])
        gs = torch.autograd.grad(loss, list(p.values()))
        losses.append(loss.item())
        with torch.no_grad():
            for (k, pk), g in zip(list(p.items()), gs):
                mu[k] = d1 * mu[k] + (1 - d1) * g
                nu[k] = d2 * nu[k] + (1 - d2) * g**2
                mh = mu[k] / (1 - d1**(s + 1))
                vh = nu[k] / (1 - d2**(s + 1))
                p[k] = (pk - lr * (mh / (torch.sqrt(vh) + 1e-8) + wd * pk)
                        ).requires_grad_()
    return p, losses


# ---------------------------------------------------------------- tests

if __name__ == "__main__":
    import numpy as np
    import gpt2_numpy as ref

    p_np = ref.init()
    r = np.random.default_rng(1)
    tk = r.integers(0, 11, (2, 6))
    y = r.integers(0, 11, (2, 6))
    loss_np, g_np = ref.gptloss(p_np, tk, y)

    p = {k: torch.tensor(v, requires_grad=True) for k, v in p_np.items()}
    loss = gptloss(p, torch.tensor(tk), torch.tensor(y))
    gs = torch.autograd.grad(loss, list(p.values()))
    worst = max(np.abs(g.numpy() - g_np[k]).max()
                for k, g in zip(p, gs))
    print(f"loss: torch {loss.item():.6f}, numpy {loss_np:.6f}")
    print(f"largest gradient difference from numpy: {worst:.2e}")
