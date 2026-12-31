"""Axial convergence and tunneling in a rectangular guide."""

import OptiFEM as fem

mesh = fem.rectangle_mesh(size=(1e-6, 0.5e-6), shape=(9, 5))
solver = fem.MaxwellSolver(space=mesh, order=2)
wavelength = 1.55e-6
length = 2e-6


def taper(z):
    """Return the local TE10 basis at distance z in metres."""
    index = 1.5 + 0.2 * z / length
    return solver.solve(wavelength=wavelength, refractive_index=index, target_index=index - 0.2, rtol=1e-10)


result, history = fem.adaptive_expansion(section_at=taper, length=length, tolerance=0.002, max_sections=64)
print("Axial refinement", history)
print("TE10 transmitted power fraction", result.transmission[0, 0])

lead = taper(0)
barrier = solver.solve(wavelength=wavelength, refractive_index=0.5, target_index=0.59j, rtol=1e-10)
plan = fem.EMEPlan(sections=[lead, barrier, lead], evanescent=True)
for width in (0.0, 0.25e-6, 0.5e-6, 1e-6):
    result = plan.solve(lengths=[0, width, 0])
    print(f"Barrier {width * 1e6:.2f} µm, transmitted fraction {result.transmission[0, 0]:.6f}")
