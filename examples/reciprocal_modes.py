"""Compare reciprocal and Hermitian duals in a bent guide and a fiber sector."""

import numpy as np
import OptiFEM as fem

wavelength = 1.55e-6  # m
guide = fem.rectangle_mesh(size=(2e-6, 1.4e-6), shape=(12, 9))
sector = fem.sector_mesh(core_radius=4.1e-6, outer_radius=32.8e-6, resolution=4, sectors=6)
r = np.linalg.norm(sector.points[sector.cells[:, :3]].mean(axis=1), axis=1)
for case in [dict(space=guide, refractive_index=1.5 + 0.002j, bend_radius=12e-6, bend_angle=0.3, target_index=1.44), dict(space=sector, refractive_index=np.where(r < 4.1e-6, 1.451 + 1e-6j, 1.444), rotation=fem.Rotation(sectors=6, harmonic=1), target_index=1.4475)]:
    settings = dict(case, wavelength=wavelength, order=2)
    right = fem.solve_vector_modes(**settings)
    left = fem.solve_backward_modes(**settings)
    dual = fem.solve_adjoint_modes(**settings)
    print("Forward, backward and adjoint indices", right.effective_indices, left.effective_indices, dual.effective_indices)
    print("Reciprocal amplitudes", right.decompose_lossy(other=right, backward=left).coefficients)
