"""One-way thermo-optic estimate on shared rectangular triangle and quad grids."""

import numpy as np
from OptiFEM import Waveguide
from OptiFEM.hybrid import mapped_mesh, solve_diffusion
from OptiFEM.optical_sizing import solve_optical_sweep
from OptiFEM.solvers import solve_modes


def run(absorbed=10.0):
    """Prescribe absorbed power in W/m per wavelength and return the hot index estimates."""
    if not np.isfinite(absorbed) or absorbed < 0:
        raise ValueError("Choose finite nonnegative absorbed power per metre.")
    guide = Waveguide(size=(2e-6, 1.5e-6), background=1.44)
    guide.add_rectangle(name="core", width=2e-6, height=0.5e-6, material=1.65)
    sweep = solve_optical_sweep(guide=guide, wavelengths=[1.31e-6, 1.55e-6], atol=1e-3, max_triangles=20000)
    if not sweep.converged:
        raise RuntimeError(sweep.message)
    section = sweep.section
    space = section.space
    x, ix = np.unique(space.points[:, 0], return_inverse=True)
    y, iy = np.unique(space.points[:, 1], return_inverse=True)
    mesh = mapped_mesh(x=x, y=y)
    nodes = ix + len(x) * iy
    np.testing.assert_array_equal(mesh.points[nodes], space.points)
    # Map triangles by their lower left bounding corner, independent of the diagonal.
    cells = space.cells
    owners = ix[cells].min(axis=1) + (len(x) - 1) * iy[cells].min(axis=1)
    if not np.all(np.bincount(owners, minlength=mesh.cell_count) == 2):
        raise ValueError("Expected two triangles per thermal cell.")
    area = np.outer(np.diff(y), np.diff(x)).ravel()
    np.testing.assert_allclose(np.bincount(owners, weights=space.measures), area, rtol=1e-12, atol=0)
    cold = np.where(section.labels == 0, 1.44, 1.65)
    for j, wavelength in enumerate(sweep.plan.wavelengths):
        v = sweep.fields[:, j][cells]
        # Exact integral of a squared, real P1 field on each triangle.
        weights = space.measures * (v.sum(axis=1) ** 2 + (v * v).sum(axis=1)) / 12
        source = absorbed * np.bincount(owners, weights=weights) / (weights.sum() * area)
        heat = solve_diffusion(mesh=mesh, conductivity=1.4, source=source, start=0, end=0, rtol=1e-11)
        left, right = (-heat.residual[ids].sum() for ids in (mesh.start, mesh.end))
        np.testing.assert_allclose(left + right, absorbed, rtol=1e-8, atol=1e-12)
        temperatures = heat.values[nodes]
        hot = cold + 1e-5 * temperatures[cells].mean(axis=1)
        indices, _ = solve_modes(space=space, wavelength=wavelength, refractive_index=hot, count=2)
        yield dict(wavelength_m=wavelength, triangles=len(cells), quads=mesh.cell_count, peak_rise_K=float(temperatures.max()), extracted_W_per_m=float(left + right), index_change=float(indices[0] - sweep.history[-1].indices[j]))


if __name__ == "__main__":
    for result in run():
        print(result)
