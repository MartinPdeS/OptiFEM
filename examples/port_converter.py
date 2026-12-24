"""Illuminate a uniform planar guide with two coherent modes."""

import numpy as np
import OptiFEM as fem

wavelength = 1e-6  # m
mesh = fem.rectangle_mesh(size=(2e-6, 1.2e-6), shape=(40, 24))
ports = fem.PlanarMaxwell(mesh=mesh, permittivity=1).ports(wavelength=wavelength)
incident = np.array([0.6, 0.8j, 0, 0])  # total power 1 W/m
outgoing, field = ports.excite(amplitudes=incident)
shifted = ports.reference_planes(left=100e-9, right=-200e-9)  # m
print("Outgoing powers (W/m)", abs(outgoing) ** 2)
print("Peak field (V/m)", abs(field).max())
np.testing.assert_allclose(np.sum(abs(outgoing) ** 2), 1, atol=1e-9)
np.testing.assert_allclose(abs(shifted), abs(ports.scattering), atol=1e-12)
