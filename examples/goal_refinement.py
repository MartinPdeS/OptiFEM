"""Refine for mean temperature in a sensor on an insulated block."""

import numpy as np
import OptiFEM as fem

mesh = fem.box_mesh(size=(1, 1, 1), shape=(5, 5, 5))  # m
x = mesh.points[mesh.cells].mean(axis=1)[:, 0]
source = 10.0 * (x < 0.25)  # W/m³
detector = 4.0 * (x > 0.75)  # 1/m³, normalized over the sensor
result = fem.solve_goal(mesh=mesh, diffusion=1, reaction=2, source=source, detector=detector, accuracy="preview")
for step in result["history"]:
    print(step["cells"], "cells, average rise (K)", step["value"], "estimated change (K)", step["estimate"])
print(result["reason"], "target (K)", result["history"][-1]["target"])
