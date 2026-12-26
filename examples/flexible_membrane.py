"""Apply a localized load to a tensioned microchannel roof."""

import numpy as np
import OptiFEM as fem

mesh = fem.box_mesh(size=(200e-6, 100e-6, 50e-6), shape=(7, 5, 4))
velocity = np.zeros_like(mesh.points)  # m/s
options = dict(mesh=mesh, dt=1e-6, density=1000, viscosity=1e-3, areal_mass=0.1, tension=1, damping=10)
idle = fem.membrane_step(previous=velocity, displacement=0, speed=0, pressure=0, **options)
x, y, _ = mesh.points[idle["nodes"]].T
pressure = -100 * np.exp(-((x - 80e-6) ** 2 + (y - 50e-6) ** 2) / (45e-6) ** 2)  # Pa
position, speed = idle["displacement"], idle["speed"]
print("Time (µs), peak inward deflection (nm), relative force imbalance")
for step in range(1, 6):
    state = fem.membrane_step(previous=velocity, displacement=position, speed=speed, pressure=pressure, **options)
    position, speed = state["displacement"], state["speed"]
    velocity = state["flow"].velocity
    print(step, -position.min() * 1e9, state["residual"])
