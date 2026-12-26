"""Stretch an irregular triangular mesh and measure the force on its right edge. Run with just meshes."""

import jax
import numpy as np

from bench.compiled import Function
from bench.poisson import mesh, time_ms


def main():
    elasticity = Function("poisson elasticity", "elasticity", "--f64")
    x, node, boundary = mesh(16)
    right = x[:, 0] == 1
    mu, lam = 2., 3.
    print("stretch     energy    restoring force")
    for stretch in (1., 1.1, 1.25, 1.5):
        # A homogeneous deformation has constant stress and zero interior forces.
        y = x * [stretch, 1.]
        args = dict(x=x, y=y, node=node, mu=mu, lam=lam)
        energy, force = map(np.asarray, elasticity(args).values())
        pull = -force[right, 0].sum()
        # Differentiate the scalar energy of this unit square by hand.
        expected = mu * (stretch - 1 / stretch) + lam * np.log(stretch) / stretch
        np.testing.assert_allclose(pull, expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(force[~boundary], 0., atol=1e-12)
        print(f"{stretch:7.2f}  {energy:9.5f}  {pull:17.5f}")

    # Rigid rotation and translation have no elastic cost.
    rotated = x @ np.array([[0., 1.], [-1., 0.]]) + [2., 1.]
    energy, force = elasticity(args | dict(y=rotated)).values()
    np.testing.assert_allclose(energy, 0., atol=1e-12)
    np.testing.assert_allclose(force, 0., atol=1e-12)
    ms = time_ms(elasticity, args, 50)
    print(f"{len(node)} triangles, energy and forces in {ms:.3f} ms on {jax.devices()[0]}")


if __name__ == "__main__":
    main()
