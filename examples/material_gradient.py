"""Measure remote heating and audit a spatial conductivity derivative."""

import numpy as np
import OptiFEM as fem

plate = fem.rectangle_mesh(size=(0.020, 0.010), shape=(40, 20))  # m, unit depth
x, y = plate.points.T
source = (x > 0.015) & (y < 0.005)
sensor = (x > 0.015) & (y > 0.007)
weights = plate.integral_weights()
load = weights * source / (weights @ source)  # 1 W total
observation = weights * sensor / (weights @ sensor)
centers = plate.points[plate.cells].mean(axis=1)
conductivity = np.where(centers[:, 0] > 0.010, 15.0, 10.0)  # W/(m K)
direction = (centers[:, 1] > 0.005).astype(float)
options = dict(space=plate, load=load, observation=observation, fixed="x_min")
result = fem.material_response(**options, coefficient=conductivity)
slope = result.gradient @ direction
print("Sensor temperature rise (K)", result.value)
print("Upper half sensitivity (K per W/(m K))", slope)
for step in (0.01, 0.005):
    upper = fem.material_response(**options, coefficient=conductivity + step * direction)
    lower = fem.material_response(**options, coefficient=conductivity - step * direction)
    difference = (upper.value - lower.value) / (2 * step)
    print("Conductivity increment", step, "centered slope", difference)
    np.testing.assert_allclose(slope, difference, rtol=2e-6, atol=1e-10)
