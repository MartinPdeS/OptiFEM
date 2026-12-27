"""Release an elliptical droplet in a periodic square and monitor phase conservation."""

import numpy as np
import OptiFEM as fem

period = 100e-6  # m
width = 2e-6  # m
x, y = (np.indices((96, 96)) / 96 - 0.5) * period
phase = np.tanh((22e-6 - np.hypot(x, 1.4 * y)) / (np.sqrt(2) * width))
velocity = np.zeros((*phase.shape, 2))  # m/s
mean = phase.mean()
dt = 1e-8  # s
print("Time (µs), energy per depth (J/m), phase drift, peak speed (mm/s)")
for step in range(1, 101):
    state = fem.droplet_step(phase=phase, velocity=velocity, size=[period, period], dt=dt, density=1000, viscosity=0.001, tension=0.01, thickness=width, mobility=1e-11)
    phase, velocity = state["phase"], state["velocity"]
    if step % 20 == 0:
        print(step * dt * 1e6, state["energy"], phase.mean() - mean, np.linalg.norm(velocity, axis=-1).max() * 1000)
np.testing.assert_allclose(phase.mean(), mean, atol=1e-12, rtol=0)
