"""Hand-written idiomatic JAX baselines for GPT-2, U-Net 1D, and UNETR 1D.

Used = measure whether `tensy.tojax` loses any performance compared to
hand-written JAX:
  - `gpt2_loss` / `gpt2_train` — idiomatic batched JAX + `lax.scan` + `jax.grad`
  - `unet_einsum` / `unetr_einsum` — idiomatic batched JAX using the same basic
    array ops as Tensy (isolates pure translation overhead: vmap, transposes)
  - `unet_lax` / `unetr_lax` — JAX using `lax.conv_general_dilated` and
    `lax.reduce_window` (measures kernel-level headroom for conv/pool lowering)
  - `unet_tuned` / `unetr_tuned` — JAX tuned for a CPU, with convolutions as
    matrix products and pooling as a reshape
  - `gpt2_fused` / `unetr_fused` — attention as one call of NVIDIA's cuDNN, in
    16 bits on a GPU
"""

from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp
import jax.scipy.special
from jax import lax

LR = 1e-4
D1 = 0.9
D2 = 0.999
WD = 0.0
K_GELU = math.sqrt(2.0 / math.pi)


## Attention over queries, keys and values [B, N, H, C], where causal hides later tokens.
def _attend(q, k, v, causal):
    scores = jnp.einsum("bnhc,bmhc->bhnm", q, k) / jnp.sqrt(q.shape[-1])
    if causal:
        mk = jnp.tril(jnp.ones(scores.shape[-2:], dtype=bool))
        scores = jnp.where(mk[None, None, :, :], scores, -jnp.inf)
    return jnp.einsum("bhnm,bmhc->bnhc", jax.nn.softmax(scores, axis=-1), v)


def _attend_cudnn(q, k, v, causal):
    return jax.nn.dot_product_attention(q, k, v, is_causal=causal, implementation="cudnn")


# ==================================================================== GPT-2

def _gelutanh(x):
    return 0.5 * x * (1.0 + jnp.tanh(K_GELU * (x + 0.044715 * x**3)))


def _layernorm(x, g, sh):
    mu = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return g * (x - mu) / jnp.sqrt(var + 1e-5) + sh


def _gpt_block(x, p, attend):
    # x: [B, N, M]
    a = _layernorm(x, p["n1"]["g"], p["n1"]["sh"])
    at = p["at"]
    z = jnp.einsum("bnm,jmhc->jbnhc", a, at["w"]) + at["bw"][:, None, None, :, :]
    o = attend(z[0], z[1], z[2], causal=True)
    r = x + jnp.einsum("bnhc,hcm->bnm", o, at["u"]) + at["bu"]

    s = _layernorm(r, p["n2"]["g"], p["n2"]["sh"])
    ff = p["ff"]
    h = _gelutanh(jnp.einsum("bnm,mf->bnf", s, ff["wa"]) + ff["ba"])
    return r + jnp.einsum("bnf,fm->bnm", h, ff["wb"]) + ff["bb"]


def gpt2_loss(p, tk, y, attend=_attend):
    # tk, y: [B, N]
    x = p["we"][tk] + p["wp"][None, :, :]

    def step(carry, bl):
        return _gpt_block(carry, bl, attend), None

    x, _ = lax.scan(step, x, p["bl"])
    xf = _layernorm(x, p["nf"]["g"], p["nf"]["sh"])
    logits = jnp.einsum("bnm,vm->bnv", xf, p["we"])
    logits = logits.astype(jnp.promote_types(logits.dtype, jnp.float32))
    lse = jax.scipy.special.logsumexp(logits, axis=-1)
    target = jnp.take_along_axis(logits, y[..., None], axis=-1)[..., 0]
    return jnp.mean(lse - target)


gpt2_fused = partial(gpt2_loss, attend=_attend_cudnn)


def gpt2_train(p0, tk, y):
    # tk, y: [S, B, N]
    zeros = jax.tree_util.tree_map(jnp.zeros_like, p0)
    grad_fn = jax.grad(gpt2_loss, argnums=0)

    def step(carry, xs):
        pp, mp, np_ = carry
        s, tk_s, y_s = xs
        g = grad_fn(pp, tk_s, y_s)
        mu = jax.tree_util.tree_map(lambda m, gi: D1 * m + (1.0 - D1) * gi, mp, g)
        nu = jax.tree_util.tree_map(lambda v, gi: D2 * v + (1.0 - D2) * (gi ** 2), np_, g)
        c1 = 1.0 - D1 ** (s + 1)
        c2 = 1.0 - D2 ** (s + 1)
        p = jax.tree_util.tree_map(
            lambda pi, mi, vi: pi - LR * ((mi / c1) / (jnp.sqrt(vi / c2) + 1e-8) + WD * pi),
            pp,
            mu,
            nu,
        )
        return (p, mu, nu), None

    (p_final, _, _), _ = lax.scan(step, (p0, zeros, zeros), (jnp.arange(tk.shape[0]), tk, y))
    return p_final


# ==================================================================== U-Net 1D

def _relu(x):
    return jnp.maximum(x, 0.0)


def _bnrelu(x, g, sh):
    mu = jnp.mean(x, axis=(0, 1), keepdims=True)
    var = jnp.mean((x - mu) ** 2, axis=(0, 1), keepdims=True)
    return _relu(g * (x - mu) / jnp.sqrt(var + 1e-5) + sh)


def _conv_einsum(x, w):
    # x: [B, P, C], w: [U, C, D]
    p, u = x.shape[1], w.shape[0]
    r = (u - 1) // 2
    idx = jnp.arange(p)[:, None] + jnp.arange(u)[None, :] - r
    ok = (idx >= 0) & (idx < p)
    xi = x[:, jnp.clip(idx, 0, p - 1), :]
    return jnp.einsum("pu,bpuc,ucd->bpd", ok, xi, w)


def _conv_lax(x, w):
    # x: [B, P, C], w: [U, C, D] -> NWC x WIO -> NWC
    return lax.conv_general_dilated(
        x, w, window_strides=(1,), padding="SAME", dimension_numbers=("NWC", "WIO", "NWC")
    )


## The same as _conv_lax, as one matrix product with the entries under the kernel side by side.
def _conv_product(x, w):
    u, p = w.shape[0], x.shape[1]
    r = (u - 1) // 2
    pad = jnp.pad(x, ((0, 0), (r, u - 1 - r), (0, 0)))
    return jnp.concatenate([pad[:, i : i + p] for i in range(u)], axis=-1) @ w.reshape(-1, w.shape[2])


def _maxpool_einsum(x):
    o = jnp.arange(x.shape[1] // 2)
    return jnp.max(x[:, 2 * o[:, None] + jnp.arange(2)[None, :], :], axis=2)


def _maxpool_lax(x):
    return lax.reduce_window(x, -jnp.inf, lax.max, (1, 2, 1), (1, 2, 1), "VALID")


## The same as _maxpool_lax.
def _maxpool_reshape(x):
    return jnp.max(x.reshape(x.shape[0], -1, 2, x.shape[2]), axis=2)


def _upconv_einsum(x, w, bs=None):
    # x: [B, O, C], w: [R, C, D] -> [B, 2*O, D]
    q = jnp.arange(x.shape[1] * 2)
    y = jnp.einsum("bqc,qcd->bqd", x[:, q // 2, :], w[q % 2])
    return y if bs is None else y + bs


def _upconv_lax(x, w, bs=None):
    # Exact stride-2 transposed conv via reshape of einsum("boc,rcd->bord"):
    # note: w[r=q%2] with x[o=q//2] is mathematically identical to einsum("boc,rcd->bord").reshape(B, 2*O, D)!
    y = jnp.einsum("boc,rcd->bord", x, w).reshape(x.shape[0], x.shape[1] * w.shape[0], w.shape[2])
    return y if bs is None else y + bs


def _make_unet(conv_fn, pool_fn, up_fn):
    def dconv(x, k):
        h = _bnrelu(conv_fn(x, k["wa"]), k["ga"], k["sa"])
        return _bnrelu(conv_fn(h, k["wb"]), k["gb"], k["sb"])

    def down(x, k):
        return dconv(pool_fn(x), k)

    def up(x, s, k):
        t = up_fn(x, k["wt"], k["bt"])
        return dconv(jnp.concatenate([s, t], axis=-1), k["k"])

    def unet(x, w):
        x1 = dconv(x, w["inc"])
        x2 = down(x1, w["d1"])
        x3 = down(x2, w["d2"])
        x4 = down(x3, w["d3"])
        x5 = down(x4, w["d4"])
        t = up(up(up(up(x5, x4, w["u1"]), x3, w["u2"]), x2, w["u3"]), x1, w["u4"])
        return jnp.einsum("bpd,dk->bpk", t, w["wo"]) + w["bo"]

    return unet


unet_einsum = _make_unet(_conv_einsum, _maxpool_einsum, _upconv_einsum)
unet_lax = _make_unet(_conv_lax, _maxpool_lax, _upconv_lax)
unet_tuned = _make_unet(_conv_product, _maxpool_reshape, _upconv_lax)


# ==================================================================== UNETR 1D

def _gelu(x):
    return 0.5 * x * (1.0 + jax.scipy.special.erf(x / math.sqrt(2.0)))


def _lrelu(x):
    return jnp.where(x > 0, x, 0.01 * x)


def _inorm(x):
    mu = jnp.mean(x, axis=1, keepdims=True)
    var = jnp.mean((x - mu) ** 2, axis=1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + 1e-5)


def _make_unetr(conv_fn, up_fn, patch_lax: bool, attend=_attend):
    def vitblock(x, k):
        a = _layernorm(x, k["ga"], k["sa"])
        z = jnp.einsum("bnm,jmhc->jbnhc", a, k["w"])
        o = attend(z[0], z[1], z[2], causal=False)
        r = x + jnp.einsum("bnhc,hcm->bnm", o, k["u"]) + k["bu"]
        s = _layernorm(r, k["gb"], k["sb"])
        h = _gelu(jnp.einsum("bnm,mf->bnf", s, k["wa"]) + k["ba"])
        return r + jnp.einsum("bnf,fm->bnm", h, k["wb"]) + k["bb"]

    def vit_enc(x, w):
        if patch_lax:
            b, p, a = x.shape
            e = jnp.einsum("bgra,ram->bgm", x.reshape(b, p // 16, 16, a), w["we"]) + w["be"] + w["pe"]
        else:
            g = jnp.arange(x.shape[1] // 16)
            xp = x[:, 16 * g[:, None] + jnp.arange(16)[None, :], :]
            e = jnp.einsum("bgra,ram->bgm", xp, w["we"]) + w["be"] + w["pe"]

        def step(carry, bl):
            y = vitblock(carry, bl)
            return y, y

        _, xl = lax.scan(step, e, w["bl"])
        return xl

    def res(x, k):
        y1 = _lrelu(_inorm(conv_fn(x, k["wa"])))
        return _lrelu(x + _inorm(conv_fn(y1, k["wb"])))

    def resp(x, k):
        y1 = _lrelu(_inorm(conv_fn(x, k["wa"])))
        return _lrelu(_inorm(jnp.einsum("bpc,cd->bpd", x, k["wp"])) + _inorm(conv_fn(y1, k["wb"])))

    def step_blk(x, k):
        return res(up_fn(x, k["wt"]), k["k"])

    def up_blk(x, s, k):
        t = up_fn(x, k["wt"])
        return resp(jnp.concatenate([t, s], axis=-1), k["k"])

    def unetr(x, w):
        z = vit_enc(x, w["vt"])
        e1 = resp(x, w["e1"])
        e2 = step_blk(step_blk(up_fn(z[3], w["t2"]), w["s2a"]), w["s2b"])
        e3 = step_blk(up_fn(z[6], w["t3"]), w["s3"])
        e4 = up_fn(z[9], w["t4"])
        zf = _layernorm(z[-1], w["vt"]["gf"], w["vt"]["sf"])
        t = up_blk(up_blk(up_blk(up_blk(zf, e4, w["u5"]), e3, w["u4"]), e2, w["u3"]), e1, w["u2"])
        return jnp.einsum("bpd,dk->bpk", t, w["wo"]) + w["bo"]

    return unetr


unetr_einsum = _make_unetr(_conv_einsum, _upconv_einsum, patch_lax=False)
unetr_lax = _make_unetr(_conv_lax, _upconv_lax, patch_lax=True)
unetr_tuned = _make_unetr(_conv_product, _upconv_lax, patch_lax=True)
unetr_fused = _make_unetr(_conv_lax, _upconv_lax, patch_lax=True, attend=_attend_cudnn)
