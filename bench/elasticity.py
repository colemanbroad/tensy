# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["jax==0.12.1", "numpy", "scipy"]
# ///
"""Stretch an irregular triangular mesh and measure the force on its right edge."""

import jax
import numpy as np

from diamond import ROOT, time_ms
from poisson import mesh
from tensy.tojax import load_files


def main():
    jax.config.update("jax_enable_x64", True)
    ns = load_files([str(ROOT / "examples" / name) for name in ("poisson.tensy", "elasticity.tensy")])
    elasticity = jax.jit(ns["elasticity"])
    x, node, boundary = mesh(16)
    right = x[:, 0] == 1
    mu, lam = 2., 3.
    print("stretch     energy    restoring force")
    for stretch in (1., 1.1, 1.25, 1.5):
        # A homogeneous deformation has constant stress and zero interior forces.
        y = x * [stretch, 1.]
        energy, forces = elasticity(x, y, node, mu, lam)
        force = np.asarray(forces)
        pull = -force[right, 0].sum()
        # Differentiate the scalar energy of this unit square by hand.
        expected = mu * (stretch - 1 / stretch) + lam * np.log(stretch) / stretch
        np.testing.assert_allclose(pull, expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(force[~boundary], 0., atol=1e-12)
        print(f"{stretch:7.2f}  {energy:9.5f}  {pull:17.5f}")

    # Rigid rotation and translation have no elastic cost.
    rotated = x @ np.array([[0., 1.], [-1., 0.]]) + [2., 1.]
    energy, forces = elasticity(x, rotated, node, mu, lam)
    np.testing.assert_allclose(energy, 0., atol=1e-12)
    np.testing.assert_allclose(forces, 0., atol=1e-12)
    inputs = jax.device_put((x, y, node, mu, lam))
    ms = time_ms(lambda: jax.block_until_ready(elasticity(*inputs)), 50)
    print(f"{len(node)} triangles, energy and forces in {ms:.3f} ms on {jax.devices()[0]}")


if __name__ == "__main__":
    main()
