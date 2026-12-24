"""Heat a dilute suspension of clusters using a single fixed RSA realization.

Run from the OptiFEM checkout with PackLab, PyMieSim, PyOptik and MomentRT.
The phase function is reduced to its first moment for P1. The aligned
cluster approximation is illustrative, without orientation averaging.
"""

from pathlib import Path
import argparse
import numpy as np
from PackLab import monte_carlo, samplers
from PackLab.units import ureg
from PyMieSim import Measure, PlaneWave, PolarizationState, Simulation, Sphere, ureg as mie_units
from PyOptik import material
import MomentRT as rt
import OptiFEM as fem

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("archive", nargs="?", type=Path)
parser.add_argument("--spot", action="store_true", help="Illuminate a disk instead of the full entry face.")
args = parser.parse_args()
wavelength = 1e-6  # m
index = fem.Material(index=material("SiO2"))(wavelength=wavelength).real + 0.002j  # prescribed extinction
width = 1.2e-6  # m
length = width * ureg.meter
domain = monte_carlo.PackingDomain(length_x=length, length_y=length, length_z=length, use_periodic_boundaries=False)
distribution = samplers.UniformRadiusSampler(minimum_radius=185 * ureg.nanometer, maximum_radius=205 * ureg.nanometer, bins=2)
options = monte_carlo.RSAOptions(random_seed=14, maximum_attempts=1000, maximum_consecutive_rejections=100, target_packing_fraction=0.024)
packing = monte_carlo.RSASimulator(domain=domain, radius_sampler=distribution, options=options).run()
radii = packing.radii.to("meter").magnitude
positions = packing.positions.to("meter").magnitude
print("Particle radii (nm)", radii * 1e9)
assert len(radii) >= 2
source = PlaneWave(wavelength=wavelength * mie_units.meter, polarization=PolarizationState(angle=0 * mie_units.degree), amplitude=1 * mie_units.volt / mie_units.meter)
isolated = np.zeros(2)
for radius in radii:
    simulation = Simulation(scatterer=Sphere(diameter=2 * radius * mie_units.meter, material=index, medium=1.0), source=source)
    isolated += np.pi * radius**2 * np.array([float(simulation.run(k).magnitude) for k in (Measure.QABS, Measure.QSCA)])
print("Isolated absorption and scattering sum (m²)", isolated)

# The clear host margin separates every particle from the PML.
depth = 0.48e-6
inner = width + 0.48e-6
side = inner + 2 * depth
for segments in (10, 14, 18):
    with fem.CAD() as cad:
        half = side * 0.5e6
        regions = {"air": [cad.occ.addBox(-half, -half, -half, 2 * half, 2 * half, 2 * half)]}
        for i, (position, radius) in enumerate(zip(positions, radii)):
            regions[f"cluster_{i}"] = [cad.occ.addSphere(*((position - width / 2) * 1e6), radius * 1e6)]
        mesh = cad.mesh(regions=regions, spacing=0.28, curvature=segments, minimum_quality=0.01)
    particles = mesh.cell_labels != mesh.region_names.index("air")
    print("Elements", len(mesh.cells), flush=True)
    field = fem.solve_scattering_3d(mesh=mesh, wavelength=wavelength, permittivity=np.where(particles, index**2, 1), pml_depth=depth, direction=(0, 0, 1), polarization=(1, 0, 0), workers=4, angular_order=12, solver="fgmres", restart=200)
    strength = field.weights * np.sum(abs(field.amplitude) ** 2, axis=1)
    asymmetry = float(strength @ field.directions[:, 2] / strength.sum())
    print("Cluster absorption, scattering (m²), g, relative optical theorem defect", field.absorption, field.scattering, asymmetry, abs(field.extinction - field.absorption - field.scattering) / field.extinction, flush=True)
    if abs(field.extinction - field.absorption - field.scattering) > 0.01 * abs(field.extinction):
        print("Warning: optical theorem defect exceeds 1%. Treat heating as exploratory.")
    assert -1 <= asymmetry <= 1 and field.absorption > 0 and field.scattering > 0

# Dilute independent clusters, with a prescribed macroscopic number density.
density = 2e16  # clusters/m³
absorption = density * field.absorption
reduced = density * field.scattering * (1 - asymmetry)
size = np.array([2, 2, 5]) * 1e-3  # m
power = 0.01  # W
shape = (11, 11, 29) if args.spot else (7, 7, 41)
units = rt.ureg
medium = rt.StructuredMedium(origin=np.zeros(3) * units.meter, size=size * units.meter)
medium.add_background(material=rt.Material(phase_function=rt.HenyeyGreenstein(), absorption=absorption / units.meter, reduced_scattering=reduced / units.meter, refractive_index=1.0))
grid = rt.CartesianMesh.from_sample(sample=medium, shape=shape)
walls = {face: rt.ReflectingBoundary() for face in ("x_min", "x_max", "y_min", "y_max")}
walls.update(z_min=rt.RobinBoundary(effective_reflectance=0), z_max=rt.RobinBoundary(effective_reflectance=0))
beam = rt.UniformSurfaceSource(face="z_min", wavelength=wavelength * units.meter, optical_power=power * units.watt)
if args.spot:
    beam = rt.SurfaceSource(face="z_min", position=np.array([1.0, 1.0, 0.0]) * units.millimeter, radius=0.5 * units.millimeter, wavelength=wavelength * units.meter, optical_power=power * units.watt)
transport = rt.Simulation(medium=medium, mesh=grid, source=beam, solver=rt.P1(boundaries=walls)).run()
fluence = transport.fluence.values.to("W/m^2").magnitude.ravel()
space = fem.box_mesh(size=size, shape=shape)
faces = space.points[space.boundary_facets, 2]
top = np.all(faces == 0, axis=1)
bottom = np.all(faces == size[2], axis=1)
if not args.spot:
    check = fem.solve_diffusion(space=space, diffusion=1 / (3 * (absorption + reduced)), absorption=absorption, leakage=0.5 * (top | bottom), boundary_source=2 * power / np.prod(size[:2]) * top)
    np.testing.assert_allclose(fluence, check, rtol=1e-8, atol=1e-9)
heating = absorption * fluence[space.cells].mean(axis=1)
absorbed = heating @ space.measures
np.testing.assert_allclose(absorbed, (space.mass(coefficient=absorption) @ fluence).sum(), rtol=1e-12, atol=0)
leakage = (space.boundary_mass(coefficient=0.5 * (top | bottom)) @ fluence).sum()
np.testing.assert_allclose(absorbed + leakage, 2 * power, atol=0, rtol=1e-8)
heat = fem.ThermalSolver(mesh=space, conductivity=0.6)
heat.set_dirichlet(boundary="z_max", value=300)
heat.add_heat_source(power_density=heating)
solution = heat.solve()
print("Transport optical thickness", size[2] * (absorption + reduced))
print("Heat (W), peak rise (K)", absorbed, solution.temperature.max() - 300)
assert absorbed > 0 and solution.temperature.max() > 300 and solution.residual < 1e-8


if args.archive:
    from optifem_studio.batch import solve_archive

    # Store x,y,z in C order regardless of the native vertex numbering.
    indices = np.rint(space.points / size * (np.array(shape) - 1)).astype(int)
    samples = np.empty(shape)
    samples[tuple(indices.T)] = absorption * fluence
    project = dict(
        name="Spot-heated suspension" if args.spot else "Heated suspension",
        format=3,
        physics="heat",
        size=(size * 1e6).tolist(),
        grid=[n - 1 for n in shape],
        items=[],
        bg=dict(sigma=1, k=0.6, eps=1, n=1, loss=0, q=0),
        voltage=1,
        electrodes="x",
        sink="z_max",
        temperature=300,
        pml=0,
        wavelength=wavelength * 1e6,
        deposition=dict(shape=list(shape), samples=samples.ravel().tolist(), watts=float(absorbed)),
    )
    data = solve_archive(project=project, output=args.archive)
    np.testing.assert_allclose(dict(data["metrics"])["Imported heat (W)"], absorbed, atol=0, rtol=1e-12)
    peak = max(next(field["values"] for field in data["fields"] if field["name"] == "Temperature"))
    print("Studio peak rise (K)", peak - 300)
    np.testing.assert_allclose(peak - 300, solution.temperature.max() - 300, atol=0, rtol=0.01)
