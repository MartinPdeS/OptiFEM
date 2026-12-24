"""Join two FEM guide sections across a matched 400 nm propagation gap."""

import numpy as np
import OptiFEM as fem

mesh = fem.rectangle_mesh(size=(2e-6, 1.2e-6), shape=(40, 24))  # m
guide = fem.PlanarMaxwell(mesh=mesh, permittivity=1)
wavelengths = np.linspace(1e-6, 1.08e-6, 5)  # m
ports = [guide.ports(wavelength=wavelength) for wavelength in wavelengths]
sections = np.stack([port.scattering for port in ports])
# Left modes 0, 1 and right modes 2, 3. The second section starts at 4.
phase = np.exp(1j * 400e-9 * np.stack([port.beta[:2] for port in ports]))
network = fem.connect_ports(scattering=[sections, sections], links=[(2, 4), (3, 5)], propagation=phase)
print("Wavelength (nm), reflected and transmitted fractions for the first mode")
for wavelength, response in zip(wavelengths, network, strict=True):
    power = abs(response[:, 0]) ** 2
    print(wavelength * 1e9, power[:2].sum(), power[2:].sum())
np.testing.assert_allclose(np.sum(abs(network) ** 2, axis=1), 1, atol=1e-9, rtol=0)
