"""Resolve TE01 loss of a concentric Bragg fiber with two independent methods."""

from math import pi, sqrt
import OptiFEM as fem

wavelength = 1.55e-6  # m
radius = 6e-6  # m
target = sqrt(1 - (3.831706 * wavelength / (2 * pi * radius)) ** 2)
layers = [(wavelength / (4 * sqrt(n * n - target**2)), n) for n in [1.45, 1.05] * 11]
fiber = dict(radius=radius, wavelength=wavelength, layers=layers, exterior=1.45, target_index=target)
references = [fem.hollow_core_reference(**fiber, digits=d) for d in (26, 40)]
mesh = []
for resolution in (4, 8, 16):
    result = fem.hollow_core_mode(**fiber, resolution=resolution)
    mesh.append(result["index"])
    print(result)
pml = [fem.hollow_core_mode(**fiber, resolution=16, **change)["index"] for change in (dict(pml_waves=4), dict(strength=4))]
report = fem.qualify_hollow_core(reference=references[0], refined_reference=references[1], mesh_indices=mesh, pml_indices=pml, wavelength=wavelength)
print(report)
if not report["passed"]:
    raise ArithmeticError("Loss unresolved")
