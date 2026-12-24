"""Optional PyMieSim, PyOptik and SuPyMode references in SI units."""

import numpy as np
from PyMieSim import Measure, PlaneWave, PolarizationState, Simulation, Sphere, ureg as mie_units
from PyOptik import material
from SuPyMode import Boundaries, CrossSection, ModeSolver, ureg
from SuPyMode.cross_section import GenericFiber
from SuPyMode.grid import FiniteDifference
import OptiFEM as fem

wavelength = 1e-6
radius = 0.2e-6
index = 1.2 + 0.01j
source = PlaneWave(wavelength=wavelength * mie_units.meter, polarization=PolarizationState(angle=0 * mie_units.degree), amplitude=1 * mie_units.volt / mie_units.meter)
mie = Simulation(scatterer=Sphere(diameter=2 * radius * mie_units.meter, material=index, medium=1.0), source=source)
reference = np.pi * radius**2 * np.array([float(mie.run(measure).magnitude) for measure in (Measure.QSCA, Measure.QABS)])
sample = fem.Sample(size=[2.16e-6] * 3, origin=[-1.08e-6] * 3)
sample.add_box(name="inner", origin=[-0.6e-6] * 3, size=[1.2e-6] * 3)
sample.add_sphere(name="particle", center=[0] * 3, radius=radius)
sample.refine_region(name="particle", resolution=radius / 3)
mesh = sample.mesh(resolution=0.24e-6)
settings = dict(mesh=mesh, wavelength=wavelength, permittivity=np.where(mesh.cell_labels == 2, index**2, 1), pml_depth=0.48e-6, workers=4)
result = fem.solve_scattering_3d(**settings, ellipticity=45)
areas = np.array([result.scattering, result.absorption])
print("Sphere scattering and absorption (m²)", areas, reference)
np.testing.assert_allclose(areas, reference, rtol=0.07, atol=0)

pressure_area = np.pi * radius**2 * float(mie.run(Measure.QPR).magnitude)
transfer = result.radiation_force(irradiance=1.0) * 299792458.0
print("Momentum transfer (m²) and Mie reference", transfer, pressure_area)
np.testing.assert_allclose(transfer[0], pressure_area, rtol=0.1, atol=0)
assert np.linalg.norm(transfer[1:]) < 0.05 * pressure_area

torque_area = result.axial_torque(irradiance=1.0) * (2 * np.pi * 299792458.0 / wavelength)
print("Torque equivalent area (m²) and Mie absorption", torque_area, reference[1])

opposite = fem.solve_scattering_3d(**settings, ellipticity=-45)
reverse_area = opposite.axial_torque(irradiance=1.0) * (2 * np.pi * 299792458.0 / wavelength)
print("Reversed helicity torque equivalent area (m²)", reverse_area)
np.testing.assert_allclose([torque_area, reverse_area], [reference[1], -reference[1]], rtol=0.07, atol=0)

wavelength = 1550e-9
silica = fem.Material(index=material("SiO2"))(wavelength=wavelength).real
print("PyOptik silica index at 1550 nm", silica)
assert 1.44 < silica < 1.45
# Match the finite Dirichlet window across both scalar propagation solvers.
fiber = GenericFiber(position=(0.0, 0.0))
fiber.create_and_add_new_structure(name="core", radius=4.5e-6, refractive_index=silica)
bounds = ureg.Quantity([-16, 16], "micrometer")
solver = ModeSolver(
    cross_section=CrossSection(fibers=[fiber], background_index=silica, x_bounds=bounds, y_bounds=bounds),
    wavelength=wavelength * ureg.meter,
    boundaries=[Boundaries()],
    grid=FiniteDifference(resolution=41),
    n_modes=1,
    n_extra_candidates=6,
    auto_label=False,
    slice_algorithm="linear",
    n_slices=9,
    inverse_taper_ratio_end=0.8,
)
modes = solver.solve()
parameters = modes.model_parameters
indices = []
for ratio in parameters.itr_list:
    # Zero exterior samples are one grid step beyond each FD endpoint.
    size = tuple((np.ptp(axis) + 2 * abs(axis[1] - axis[0])) * ratio for axis in (parameters.x_vector, parameters.y_vector))
    section = fem.rectangle_mesh(size=size, shape=(31, 31))
    indices.append(fem.solve_modes(space=section, wavelength=wavelength, refractive_index=silica)[0][0])
print("Taper effective indices", indices, modes[0].index.data)
np.testing.assert_allclose(indices, modes[0].index.data, atol=3e-5, rtol=0)
