"""Transfer the reaction from a thermally agitated suspension to the fluid."""

import numpy as np
import OptiFEM as fem

mesh = fem.box_mesh(size=(100e-6,) * 3, shape=(5, 5, 5))
rng = np.random.default_rng(42)
diameters = np.array([2, 3, 4]) * 1e-6  # m
positions = np.array([[30, 40, 50], [50, 60, 50], [70, 55, 50]]) * 1e-6  # m
speed = np.zeros_like(positions)  # m/s
flow = np.zeros_like(mesh.points)
dt = 1e-8  # s
for _ in range(10):
    force = fem.particle_force(positions=positions, diameter=diameters, acoustic_energy=1, contrast=0.15, wavelength=200e-6)
    state = fem.suspension_step(mesh=mesh, previous=flow, dt=dt, density=1000, viscosity=0.001, boundary_velocity=0, positions=positions, velocities=speed, diameter=diameters, particle_density=1050, stiffness=0.001, temperature=293.15, rng=rng, external_force=force)
    flow = state["flow"].velocity
    positions, speed = state["positions"], state["velocities"]
print("Centers (µm)", positions * 1e6)
print("Peak fluid speed (µm/s)", np.linalg.norm(flow, axis=1).max() * 1e6)
