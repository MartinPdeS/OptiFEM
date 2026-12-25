"""Write a reproducible check of two independent port families as JSON."""

import json
import numpy as np
import OptiFEM as fem

wavelength = 1e-6
length = 0.6e-6
width = 1.2e-6
height = 0.4e-6
orders = np.arange(1, 3)
reference = np.sqrt((2 * np.pi / wavelength) ** 2 - (orders * np.pi / width) ** 2)
records = []
for divisions in (4, 6, 8):
    mesh = fem.box_mesh(size=(width, height, length), shape=(2 * divisions + 1, divisions + 1, divisions + 1))
    device = fem.MaxwellVolume(mesh=mesh, port_axis=2)
    ports = device.ports(wavelength=wavelength)
    audit = fem.verify_network(scattering=ports.scattering, lossless=True, tolerance=1e-8)
    error = float(max(abs(ports.beta[:2] / reference - 1)))
    records.append(dict(cells=len(mesh.cells), beta_per_m=ports.beta[:2].tolist(), relative_error=error, residual=float(max(ports.residuals)), **audit))
    assert ports.left_count == 2 and audit["passed"] and max(ports.residuals) < 1e-9
assert records[-1]["relative_error"] < records[0]["relative_error"] and error < 0.01
mesh = fem.box_mesh(size=(0.3e-6, 0.25e-6, wavelength), shape=(5, 5, 17))
network = fem.solve_tem_network(mesh=mesh, wavelength=wavelength)
audit = fem.verify_network(scattering=network.scattering, lossless=True)
assert audit["passed"] and abs(network.reverse.s21 - 1) < 0.02
print(json.dumps(dict(engine=fem.__version__, wavelength_m=wavelength, reference_per_m=reference.tolist(), conducting_guide=records, tem=audit), indent=2, allow_nan=False))
