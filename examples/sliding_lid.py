"""Drive a tangential elastic lid over a shear-thinning fluid in a 1 mm cavity."""

import numpy as np
import OptiFEM as fem

mesh = fem.box_mesh(size=(1e-3, 1e-3, 1e-3), shape=(5, 5, 5))
closure = fem.FlowClosure(model="carreau", scale=0.01, exponent=0.6, plateau=0.001)  # s, dimensionless, Pa s
velocity = np.zeros_like(mesh.points)  # m/s
speed = 0.0  # m/s
displacement = 0.0  # m
dt = 1e-4  # s
mass = 1e-7  # kg
spring = 0.01  # N/m
damping = 1e-5  # N s/m
drive = 1e-6  # N
print("Time (ms), lid displacement (µm), fluid force (µN)")
for step in range(1, 11):
    wall = fem.sliding_wall_step(mesh=mesh, previous=velocity, dt=dt, viscosity=0.005, density=1000, wall="z_max", direction=[1, 0, 0], mass=mass, stiffness=spring, damping=damping, displacement=displacement, speed=speed, drive=drive, closure=closure)
    velocity = wall["flow"].velocity
    displacement, speed = wall["displacement"], wall["speed"]
    print(step * dt * 1000, displacement * 1e6, wall["force"] * 1e6)
