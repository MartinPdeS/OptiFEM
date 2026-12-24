"""Emit ten reference families with ten parameter settings each as JSON."""

import json
import numpy as np
import OptiFEM as fem


def record(*, problem, parameter, value, reference, tolerance):
    """Check a nonzero scalar reference in SI units and retain its relative error."""
    error = float(abs(value / reference - 1))
    records.append(dict(problem=problem, parameter=parameter, value=float(value), reference=float(reference), tolerance=tolerance, relative_error=error, passed=error <= tolerance))


records = []
plane = fem.rectangle_mesh(size=(1, 1), shape=(6, 6))
nodes = np.unique(plane.boundary_facets)
box = fem.box_mesh(size=(1, 0.8, 0.6), shape=(4, 4, 4))
solid_mesh = fem.box_mesh(size=(1, 1, 1), shape=(3, 3, 3))
solid = fem.ElasticSolid(space=solid_mesh, young=1e6, poisson=0, clamp="x_min")
mask = np.zeros(len(solid_mesh.boundary_facets))
mask[solid_mesh.face_indices(name="x_max")] = 1
load = solid_mesh.integral_weights(boundary=True, coefficient=mask)[:, None] * np.array([1e6, 0, 0])

for i in range(1, 11):
    scale = i / 10
    current = fem.CurrentSolver(mesh=plane, conductivity=2)
    current.set_voltage(boundary="x_min", voltage=scale)
    current.set_voltage(boundary="x_max", voltage=0)
    record(problem="DC power per depth", parameter=dict(voltage=scale), value=current.solve().dissipated_power, reference=2 * scale**2, tolerance=1e-10)

    capacitor = fem.ElectrostaticSolver(mesh=plane, permittivity=1 + scale)
    capacitor.set_voltage(boundary="y_min", voltage=0)
    capacitor.set_voltage(boundary="y_max", voltage=i)
    record(problem="Parallel plate field", parameter=dict(voltage=i), value=capacitor.solve().electric_field[:, 1].mean(), reference=-i, tolerance=1e-10)

    heat = fem.ThermalSolver(mesh=plane, conductivity=scale)
    heat.set_temperature(boundary="x_min", temperature=300)
    heat.set_temperature(boundary="x_max", temperature=295)
    record(problem="Slab flux", parameter=dict(conductivity=scale), value=heat.solve().flux[:, 0].mean(), reference=5 * scale, tolerance=1e-9)

    pulse = fem.EnthalpyHeat(mesh=plane, conductivity=2, capacity=4, slope=0.01, reference=300)
    state = pulse.solve(initial=300, step=scale, source=40)
    record(problem="Heat capacity ramp", parameter=dict(seconds=scale), value=state.values.mean() - 300, reference=100 * (np.sqrt(1 + 0.2 * scale) - 1), tolerance=1e-6)

    velocity = np.zeros_like(plane.points)
    velocity[:, 0] = scale * plane.points[:, 1]
    flow = fem.laminar_flow(mesh=plane, viscosity=1, density=1, boundary_velocity=velocity[nodes])
    record(problem="Couette speed", parameter=dict(lid_speed=scale), value=flow.velocity[:, 0].mean(), reference=scale / 2, tolerance=1e-7)

    strain = scale / 8
    stretch = solid.finite_strain(forces=load * strain)
    record(problem="Neo-Hookean bar", parameter=dict(traction=1e6 * strain), value=stretch.displacement[:, 0].max(), reference=strain + np.sqrt(1 + strain**2) - 1, tolerance=1e-7)

    ring = fem.Microring(radius=(3 + scale) * 1e-6)
    result = ring.study(sectors=48, power=1e-4, tolerance=0)
    area = 2 * np.pi * ring.radius * ring.width
    record(problem="Annular heat", parameter=dict(radius=ring.radius), value=result["rise"], reference=1e-4 * (ring.buried / 1.4 + ring.height / 390) / area, tolerance=0.003)
    gap = -ring.decay * np.log((1 - 10 ** (-ring.loss * 2 * np.pi * ring.radius / 10)) / ring.coupling)
    record(problem="Critical coupling", parameter=dict(radius=ring.radius), value=result["optimal_gap"], reference=gap, tolerance=1e-8)

    epsilon = 1 + scale + 0.01j
    target = 299792458 * np.hypot(1, 1 / 0.8) / (2 * np.sqrt(epsilon))
    cavity = fem.MaxwellVolume(mesh=box, permittivity=epsilon).modes(target=target, count=1)
    record(problem="PEC resonance", parameter=dict(real_permittivity=1 + scale), value=cavity.frequency[0].real, reference=target.real, tolerance=0.012)

    vector = np.array([scale, 1, -0.4])
    frequency = 299792458 * np.linalg.norm(vector) / (2 * np.pi)
    modes = fem.MaxwellVolume(mesh=box, wavevector=vector).modes(target=0.995 * frequency, count=2)
    worst = np.argmax(abs(modes.frequency - frequency))
    record(problem="Bloch dispersion", parameter=dict(kx=scale), value=modes.frequency[worst].real, reference=frequency, tolerance=0.006)

print(json.dumps(records, indent=2, allow_nan=False))
if not all(row["passed"] for row in records):
    raise SystemExit("Reference tolerance exceeded")
