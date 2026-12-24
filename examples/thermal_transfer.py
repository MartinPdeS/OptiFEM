"""Transfer absorbed laser power from a fine optical grid to a heat sink."""

import numpy as np
import OptiFEM as fem

size = (20e-6, 20e-6, 5e-6)  # m
optical = fem.box_mesh(size=size, shape=(25, 25, 11))
spot = np.sum((optical.points[:, :2] - 10e-6) ** 2, axis=1)
density = np.exp(-2 * spot / (4e-6) ** 2 - optical.points[:, 2] / 2e-6)
absorbed = 1e-3  # W
density *= absorbed / (optical.integral_weights() @ density)
for count in (7, 11, 15):
    thermal = fem.box_mesh(size=size, shape=(count, count, 7))
    transfer = fem.FieldTransfer(source=thermal, target=optical)
    projected = transfer.conservative_density(values=density)
    cells = projected[thermal.cells].mean(axis=1)
    heat = fem.ThermalSolver(mesh=thermal, conductivity=1.4)  # W/(m K)
    heat.set_dirichlet(boundary="z_max", value=300)  # K
    heat.add_heat_source(power_density=cells)  # W/m³
    solution = heat.solve()
    print(len(cells), "tetrahedra, deposited (W)", thermal.measures @ cells, "peak rise (K)", solution.temperature.max() - 300)
    np.testing.assert_allclose(thermal.measures @ cells, absorbed, atol=0, rtol=1e-12)
