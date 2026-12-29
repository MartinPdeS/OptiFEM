"""Lossy rectangular optical core with open cladding, at 1.55 micrometres."""

import numpy as np
import OptiFEM as fem

wavelength = 1.55e-6  # m
# Remove a corner through the entire length to make L-shaped apertures.
box = fem.box_mesh(size=(2e-6, 1.6e-6, 0.3e-6), shape=(13, 13, 4))
corner = (box.points[:, 0] > 1.51e-6) & (box.points[:, 1] > 1.21e-6)
used, local = np.unique(box.cells[~corner[box.cells].any(axis=1)].ravel(), return_inverse=True)
mesh = fem.FunctionSpace(points=box.points[used], cells=local.reshape(-1, 4))
x, y, _ = mesh.points[mesh.cells].mean(axis=1).T
core = (abs(x - 1e-6) < 0.5e-6) & (abs(y - 0.8e-6) < 0.4e-6)
eps = np.where(core, (2 + 0.008j) ** 2, 1.0)
device = fem.MaxwellVolume(mesh=mesh, permittivity=eps, radiation=True)
planes = mesh.points[mesh.boundary_facets, 2]
ports = [dict(faces=np.flatnonzero((planes == end).all(axis=1)), target_index=1.8) for end in (planes.min(), planes.max())]
network = device.open_ports(wavelength=wavelength, apertures=ports, padding=0.4e-6, pml_thickness=0.9e-6, spacing=0.15e-6)
outgoing, edges = network.excite(amplitudes=[1, 0])
print("Port indices", network.beta * wavelength / (2 * np.pi))
print("Selected channel powers (W)", abs(outgoing) ** 2)
print("Relative residuals", network.residuals)
print("Uniform guide power estimate (W)", np.exp(-2 * network.beta[0].imag * 0.3e-6))
