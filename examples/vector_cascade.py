"""Optimize a dielectric insert, then cascade two devices with matched reference planes."""

import numpy as np
import OptiFEM as fem

mesh = fem.box_mesh(size=(750e-9, 400e-9, 600e-9), shape=(3, 3, 6))
z = mesh.points[mesh.cells, 2].mean(1)
film = (z > 200e-9) & (z < 400e-9)
band = np.linspace(960e-9, 1040e-9, 9)  # m
# Relative permittivity offsets model batch variation in the deposited film.
result = fem.optimize_volume_port(mesh=mesh, wavelengths=band[::4], background=1.0, regions=np.where(film, 0, -1), initial=[1.6], bounds=[[1.2, 2.0]], incident=0, outgoing=1, offsets=[[-0.02], [0.02]], iterations=3)
print("Nominal relative permittivity", result.parameters[0])
print("Wavelength (nm), cascaded power transmission for low, nominal and high permittivity")
powers = []
for shift in (-0.02, 0.0, 0.02):
    # Illustrative linear dispersion around 1 µm.
    samples = fem.port_sweep(mesh=mesh, wavelengths=band, permittivity=lambda wl, shift=shift: np.where(film, result.parameters[0] + shift + 0.1 * (wl / 1e-6 - 1), 1.0))
    cascade = fem.connect_ports(scattering=[samples, samples], links=[(1, 2)])
    np.testing.assert_allclose(np.sum(abs(cascade) ** 2, axis=1), 1, atol=1e-9)
    powers.append(abs(cascade[:, 1, 0]) ** 2)
for wavelength, fractions in zip(band, np.array(powers).T, strict=True):
    print(wavelength * 1e9, *fractions)
