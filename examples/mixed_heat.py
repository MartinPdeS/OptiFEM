"""Solve for temperature and heat flux together on a unit square."""

import numpy as np
import OptiFEM as fem

length = 1.0  # m
conductivity = 2.0  # W/(m K)
rise = 10.0  # K
mesh = fem.rectangle_mesh(size=(length, length), shape=(12, 12))
fields = fem.MixedSpace(space=mesh, fields={"temperature": 1, "flux": 2})
elements = fem.AffineElements(space=mesh)

# Least squares for q + k grad(T) = 0 and length div(q) = 0.
coupling = elements.bilinear(test="vector", trial="gradient", coefficient=conductivity)
flux_mass = elements.bilinear(test="vector", trial="vector")
balance = elements.bilinear(test="divergence", trial="divergence", coefficient=length**2)
matrix = fields.assemble(
    blocks={
        ("temperature", "temperature"): mesh.stiffness(coefficient=conductivity**2),
        ("flux", "temperature"): coupling,
        ("temperature", "flux"): coupling.transpose(0, 2, 1),
        ("flux", "flux"): flux_mass + balance,
    }
)

# Fix the temperature rise at both ends and insulate the horizontal edges.
temperature = fields.dofs(field="temperature")
flux = fields.dofs(field="flux")
x, y = mesh.points.T
ends = (x == 0) | (x == length)
sides = (y == 0) | (y == length)
system = fem.ConstrainedSystem(
    matrix=matrix,
    dofs=np.concatenate([temperature[ends], flux[sides, 1]]),
    values=np.concatenate([rise * x[ends] / length, np.zeros(sides.sum())]),
)
result = system.solve(rhs=np.zeros(fields.size))
print("Mean rise (K)", mesh.integral_weights() @ result.values[temperature] / length**2)
print("Mean heat flux (W/m²)", mesh.integral_weights() @ result.values[flux] / length**2)
print("Relative residual", result.relative_residual[0])
np.testing.assert_allclose(result.values[temperature], rise * x / length, atol=1e-10)
np.testing.assert_allclose(result.values[flux[:, 0]], -conductivity * rise / length, atol=1e-10)
np.testing.assert_allclose(result.values[flux[:, 1]], 0, atol=1e-10)
