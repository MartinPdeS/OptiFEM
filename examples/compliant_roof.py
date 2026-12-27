"""Compress a liquid-filled microchannel through a compliant roof with a fixed outlet."""

import numpy as np
import OptiFEM as fem

size = np.array([400, 100, 50]) * 1e-6  # m
reference = fem.box_mesh(size=size, shape=(8, 4, 4))
x, y, z = (reference.points / size).T
mode = np.zeros_like(reference.points)
# Unit deflection at roof center, fixed perimeter, linear continuation to floor.
mode[:, 2] = 16 * x * (1 - x) * y * (1 - y) * z
mode[np.isclose(x, 1)] = 0
velocity = np.zeros_like(mode)  # m/s
amplitude = 0.0  # m
speed = 0.0  # m/s
dt = 1e-6  # s
drive = -1e-6  # N
print("Time (µs), roof motion (nm), fluid force (µN)")
for step in range(1, 11):
    state = fem.compliant_channel_step(mesh=reference, previous=velocity, mode=mode, dt=dt, viscosity=0.001, density=1000, mass=1e-9, stiffness=1, damping=1e-5, displacement=amplitude, speed=speed, drive=drive)
    velocity = state["flow"].velocity
    amplitude, speed = state["displacement"], state["speed"]
    print(step * dt * 1e6, amplitude * 1e9, state["force"] * 1e6)
