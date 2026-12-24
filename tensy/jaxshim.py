"""NumPy stand-in for the subset of JAX used by `tensy.tojax`.

Lets translated Tensy modules run and be verified numerically when JAX isn't
installed:

    from tensy import jaxshim
    with jaxshim.installed():
        exec(source, ns)

`vmap` and `lax.scan` run as Python loops and `grad` uses central differences.
"""

from __future__ import annotations

import contextlib
import math
import sys
import types

import numpy as np


def _leaves(t):
    if isinstance(t, dict):
        out = []
        for k in t:
            out += _leaves(t[k])
        return out
    if isinstance(t, (tuple, list)):
        out = []
        for x in t:
            out += _leaves(x)
        return out
    return [t]


def tree_map(f, t, *rest):
    if isinstance(t, dict):
        return {k: tree_map(f, t[k], *[r[k] for r in rest]) for k in t}
    if isinstance(t, (tuple, list)):
        return type(t)(tree_map(f, x, *[r[i] for r in rest]) for i, x in enumerate(t))
    return f(t, *rest)


def _stack(outs):
    if not outs or outs[0] is None:
        return None
    return tree_map(lambda *xs: np.stack([np.asarray(x) for x in xs]), outs[0], *outs[1:])


def vmap(f, in_axes=0, out_axes=0):
    if out_axes != 0:
        raise NotImplementedError("jaxshim.vmap: out_axes must be 0")

    def g(*args):
        ia = in_axes if isinstance(in_axes, tuple) else (in_axes,) * len(args)
        n = None
        for a, ax in zip(args, ia):
            if ax is not None:
                n = np.shape(_leaves(a)[0])[ax]
                break
        if n is None:
            raise ValueError("vmap: no argument is mapped")
        if n == 0:
            # Infer the empty output tree from one shape-only example.
            def example(x, axis):
                a = np.asarray(x)
                return np.zeros(np.delete(a.shape, axis), dtype=a.dtype)
            sample = [
                a if ax is None else tree_map(lambda x: example(x, ax), a)
                for a, ax in zip(args, ia)
            ]
            return tree_map(lambda x: np.asarray(x)[None][:0], f(*sample))
        outs = []
        for i in range(n):
            sl = [
                a if ax is None else tree_map(lambda x: np.take(x, i, axis=ax), a)
                for a, ax in zip(args, ia)
            ]
            outs.append(f(*sl))
        return _stack(outs)

    return g


def scan(f, init, xs, reverse=False):
    carry, ys = init, []
    leaves = _leaves(xs)
    if not leaves:
        raise ValueError("scan: xs has no array leaves")
    n = len(leaves[0])
    indices = range(n - 1, -1, -1) if reverse else range(n)
    for i in indices:
        carry, y = f(carry, tree_map(lambda x: x[i], xs))
        ys.append(y)
    if reverse:
        ys.reverse()
    return carry, _stack(ys)


_erf = np.vectorize(math.erf)


def grad(f, argnums=0, eps=1e-6):
    """Central finite differences over scalar-valued functions of pytrees."""
    def g(*args):
        args = list(args)
        x = tree_map(lambda a: np.array(a, dtype=float), args[argnums])

        def one(a):
            out = np.zeros_like(a)
            for idx in np.ndindex(a.shape):
                old = a[idx]
                a[idx] = old + eps
                args[argnums] = x
                up = float(f(*args))
                a[idx] = old - eps
                args[argnums] = x
                dn = float(f(*args))
                a[idx] = old
                out[idx] = (up - dn) / (2 * eps)
            return out

        return tree_map(one, x)

    return g


def stop_gradient(x):
    return x


def conv_general_dilated(lhs, rhs, window_strides, padding, dimension_numbers=None):
    # 1D NWC x WIO -> NWC SAME/VALID stand-in for testing without JAX
    stride = window_strides[0]
    p, u = lhs.shape[1], rhs.shape[0]
    if padding == "SAME":
        r = (u - 1) // 2
        idx = np.arange(0, p, stride)[:, None] + np.arange(u)[None, :] - r
        ok = (idx >= 0) & (idx < p)
        xi = lhs[:, np.clip(idx, 0, p - 1), :]
        return np.einsum("pu,npuc,ucd->npd", ok, xi, rhs)
    idx = np.arange(0, p - u + 1, stride)[:, None] + np.arange(u)[None, :]
    xi = lhs[:, idx, :]
    return np.einsum("npuc,ucd->npd", xi, rhs)


def reduce_window(operand, init_value, computation, window_dimensions, window_strides, padding):
    # 1D VALID max/min window stand-in (used by maxpool under vmap)
    w = window_dimensions[0]
    s = window_strides[0]
    n = (operand.shape[0] - w) // s + 1
    idx = np.arange(n)[:, None] * s + np.arange(w)[None, :]
    return np.max(operand[idx], axis=1)


def _module(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    return m


def _segment(op, identity):
    def reduce(data, segment_ids, num_segments, **kwargs):
        if data.dtype == np.bool_ and np.isinf(identity):
            initial = identity > 0
        elif np.issubdtype(data.dtype, np.integer) and np.isinf(identity):
            limits = np.iinfo(data.dtype)
            initial = limits.min if identity < 0 else limits.max
        else:
            initial = identity
        out = np.full((num_segments,) + data.shape[1:], initial, dtype=data.dtype)
        op.at(out, segment_ids, data)
        return out
    return reduce


def build():
    jnp = _module("jax.numpy")
    jnp.__dict__.update({k: getattr(np, k) for k in dir(np) if not k.startswith("_")})
    lax = _module(
        "jax.lax",
        scan=scan,
        stop_gradient=stop_gradient,
        conv_general_dilated=conv_general_dilated,
        reduce_window=reduce_window,
        max=np.maximum,
    )
    def tree_leaves(tree):
        leaves = []
        tree_map(leaves.append, tree)
        return leaves

    tree_util = _module("jax.tree_util", tree_map=tree_map, tree_leaves=tree_leaves)
    special = _module("jax.scipy.special", erf=_erf)
    scipy = _module("jax.scipy", special=special)
    jax = _module(
        "jax",
        numpy=jnp,
        ops=_module("jax.ops", segment_sum=_segment(np.add, 0), segment_prod=_segment(np.multiply, 1),
                    segment_min=_segment(np.minimum, np.inf), segment_max=_segment(np.maximum, -np.inf)),
        lax=lax,
        tree_util=tree_util,
        scipy=scipy,
        jit=lambda f: f,
        checkpoint=lambda f, **kwargs: f,
        device_put=lambda x: x,
        ensure_compile_time_eval=contextlib.nullcontext,
        enable_x64=lambda: lambda f: f,
        vmap=vmap,
        grad=grad,
        value_and_grad=lambda f, argnums=0: lambda *xs: (f(*xs), grad(f, argnums)(*xs)),
    )
    return {
        "jax": jax,
        "jax.numpy": jnp,
        "jax.lax": lax,
        "jax.tree_util": tree_util,
        "jax.scipy": scipy,
        "jax.scipy.special": special,
    }


@contextlib.contextmanager
def installed():
    mods = build()
    saved = {k: sys.modules.get(k) for k in mods}
    sys.modules.update(mods)
    try:
        yield mods["jax"]
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
