# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["jax==0.12.1", "numpy", "scipy", "plotly"]
# ///
"""Run with uv run bench/poisson.py [--plot /tmp/poisson.html].

Solve -Δu = 2π² sin(πx) sin(πy) on the unit square, with u = (x-y)/4
on the boundary. Sample the source at triangle centroids. Compare the
matrix-free solve with sparse assembly and the exact continuum solution.
"""
import argparse

import jax
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay

from diamond import ROOT, time_ms
from tensy.tojax import load_files


def mesh(n):
    """Triangulate a square with randomly perturbed interior vertices."""
    x = np.indices((n + 1, n + 1)).reshape(2, -1).T / n
    fixed = ((x == 0) | (x == 1)).any(axis=1)
    rng = np.random.default_rng(42)
    x[~fixed] += rng.uniform(-0.3, 0.3, x[~fixed].shape) / n
    return x, Delaunay(x).simplices, fixed


def assembled(x, node, source, fixed, value):
    # Interpolate the three linear basis functions independently on each triangle.
    points = x[node]
    vandermonde = np.concatenate([np.ones((*points.shape[:2], 1)), points], axis=2)
    area = np.abs(np.linalg.det(vandermonde)) / 2
    grad = np.linalg.inv(vandermonde)[:, 1:, :]
    local = area[:, None, None] * (grad.transpose(0, 2, 1) @ grad)
    i, j = np.broadcast_arrays(node[:, :, None], node[:, None, :])
    K = coo_matrix((local.ravel(), (i.ravel(), j.ravel())), shape=(len(x), len(x))).tocsr()
    b = np.bincount(node.ravel(), np.repeat(area * source / 3, 3))
    u = np.where(fixed, value, 0.)
    u[~fixed] = spsolve(K[~fixed][:, ~fixed], (b - K @ u)[~fixed])
    return u


def plot(path, x, node, u, exact):
    import plotly.graph_objects as go

    i, j, k = node.T
    fig = go.Figure(go.Mesh3d(
        x=x[:, 0], y=x[:, 1], z=u, i=i, j=j, k=k, intensity=u,
        colorscale="Viridis", colorbar_title="u", customdata=u - exact,
        hovertemplate="x %{x:.3f} · y %{y:.3f}<br>u %{z:.5f}<br>error %{customdata:.2e}<extra></extra>"))
    edges = np.column_stack((i, j, k, i))
    # Lift the wireframe slightly so the surface doesn't hide its own edges.
    xyz = np.column_stack((x, u + 0.005))[edges]
    lines = np.pad(xyz, ((0, 0), (0, 1), (0, 0)), constant_values=np.nan).reshape(-1, 3)
    fig.add_scatter3d(x=lines[:, 0], y=lines[:, 1], z=lines[:, 2], mode="lines",
                      line=dict(width=2, color="#192f49"), hoverinfo="skip")
    fig.update_layout(
        title=f"Poisson solution · {len(node):,} triangles",
        scene=dict(zaxis_title="u", aspectratio=dict(x=1, y=1, z=0.72),
                   camera_eye=dict(x=1.35, y=0.85, z=1.1)),
        margin=dict(l=0, r=0, b=0, t=60), showlegend=False)
    fig.write_html(path, include_plotlyjs=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", metavar="FILE", help="save an interactive HTML surface")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    ns = load_files([str(ROOT / "examples/poisson.tensy")])
    solve = jax.jit(ns["poisson"], static_argnames=("steps",))

    print(jax.devices()[0], "float64, median warm solve including geometry")
    print("vertices  triangles  steps  max vs sparse  RMS vs exact  time (ms)")
    for n in (8, 16, 32, 64):
        x, node, fixed = mesh(n)
        value = (x[:, 0] - x[:, 1]) / 4
        exact = value + np.sin(np.pi * x).prod(axis=1)
        source = 2 * np.pi**2 * np.sin(np.pi * x[node].mean(axis=1)).prod(axis=1)
        ref = assembled(x, node, source, fixed, value)
        # Deliberately give Tensy both clockwise and counterclockwise triangles.
        mixed = node.copy()
        mixed[::2] = node[::2, ::-1]
        inputs = jax.device_put((x, mixed, source, fixed, value))
        steps = 5 * n

        def run():
            return solve(*inputs, steps=steps, tol=1e-10).block_until_ready()

        u = np.asarray(run())
        np.testing.assert_array_equal(u[fixed], value[fixed])
        np.testing.assert_allclose(u, ref, atol=1e-9, rtol=0, equal_nan=False)
        rms = np.sqrt(np.mean((u - exact) ** 2))
        ms = time_ms(run, 10)
        diff = np.max(np.abs(u - ref))
        print(f"{len(x):8}  {len(node):9}  {steps:5}  {diff:13.2e}  {rms:12.2e}  {ms:9.3f}")
        if args.plot and n == 16:
            plot(args.plot, x, node, u, exact)


if __name__ == "__main__":
    main()
