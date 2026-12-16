"""Cross-check the examples with the optional MomentRT and PyFiberModes packages."""

from pathlib import Path
import runpy
import numpy as np
import MomentRT as rt
import OptiFEM as fem
from PyFiberModes import HE11, LP01
from PyFiberModes.fiber import load_fiber
from PyFiberModes.units import ureg

examples = Path(__file__).resolve().parents[1] / "examples"
slab = runpy.run_path(str(examples / "slab.py"))
units = rt.ureg
sample = rt.StructuredMedium(origin=np.zeros(3) * units.meter, size=slab["size"] * units.meter)
sample.add_background(
    material=rt.Material(
        phase_function=rt.HenyeyGreenstein(),
        absorption=slab["absorption"] / units.meter,
        reduced_scattering=slab["reduced_scattering"] / units.meter,
        refractive_index=1.4,
    )
)
mesh = rt.CartesianMesh.from_sample(sample=sample, shape=(9, 9, 33))
boundaries = {face: rt.ReflectingBoundary() for face in ("x_min", "x_max", "y_min", "y_max")}
boundaries.update(
    z_min=rt.RobinBoundary(effective_reflectance=0),
    z_max=rt.RobinBoundary(effective_reflectance=0),
)
source = rt.UniformSurfaceSource(face="z_min", wavelength=970 * units.nm, optical_power=slab["power"] * units.watt)
result = rt.Simulation(medium=sample, mesh=mesh, source=source, solver=rt.P1(boundaries=boundaries)).run()
reference = result.fluence.values.to("W/m^2").magnitude.ravel()
relative_error = np.linalg.norm(slab["fluence"] - reference) / np.linalg.norm(reference)
print(f"MomentRT relative nodal error = {relative_error:.3e}")
np.testing.assert_allclose(slab["fluence"], reference, rtol=1e-10)

fiber = runpy.run_path(str(examples / "fiber.py"))
smf = load_fiber(fiber_name="SMF28", wavelength=fiber["wavelength"] * ureg.meter, add_air_layer=False)
np.testing.assert_allclose(smf.index_list.magnitude, [fiber["core_index"], fiber["cladding_index"]], rtol=1e-10)
np.testing.assert_allclose(smf.radius.to("m").magnitude, fiber["core_radius"], rtol=1e-10, atol=0)
effective_index = smf.get_effective_index(mode=LP01).magnitude
print(f"PyFiberModes LP01 effective index = {effective_index:.9f}")
print(f"Absolute index error = {abs(fiber['indices'][0] - effective_index):.3e}")
np.testing.assert_allclose(fiber["indices"][0], effective_index, atol=5e-8, rtol=0)

structured = runpy.run_path(str(examples / "structured_sample.py"))["space"]
tetrahedral = rt.TetrahedralMesh(points=structured.points * units.meter, tetrahedra=structured.cells)
np.testing.assert_array_equal(tetrahedral.tetrahedra, structured.cells)
np.testing.assert_allclose(structured.measures.sum(), 500e-9)
np.testing.assert_allclose(structured.boundary_measures.sum(), 400e-6)
print("MomentRT accepted the native layered mesh.")

vector_reference = smf.get_effective_index(mode=HE11).magnitude
errors = []
for resolution in (3, 5, 7):
    section = fem.fiber_mesh(core_radius=fiber["core_radius"], outer_radius=8 * fiber["core_radius"], resolution=resolution)
    radius = np.linalg.norm(section.points[section.cells], axis=2).max(axis=1)
    index = np.where(radius <= fiber["core_radius"] * (1 + 1e-12), fiber["core_index"], fiber["cladding_index"])
    pair = fem.solve_vector_modes(space=section, wavelength=fiber["wavelength"], refractive_index=index, target_index=1.4475, count=2)
    errors.append(np.max(np.abs(pair.effective_indices - vector_reference)))
    print(f"{len(section.cells)} triangles, HE11 pair maximum index error = {errors[-1]:.3e}")
assert np.all(np.diff(errors) < 0) and errors[-1] < 1e-5

# Hold field degree, interface vertices, boundary radius and shift fixed.
for resolution in (3, 5, 7):
    error_by_geometry = []
    for geometry_order in (1, 2):
        guide = fem.geometries.StepIndexFiber(core_radius=fiber["core_radius"], outer_radius=8 * fiber["core_radius"], core=fiber["core_index"], cladding=fiber["cladding_index"], resolution=resolution, geometry_order=geometry_order)
        modes = guide.solve(wavelength=fiber["wavelength"], target_index=1.4475, count=2, order=2)
        error_by_geometry.append(np.max(np.abs(modes.effective_indices - vector_reference)))
    print(f"{len(modes.space.cells)} triangles, order-two HE11 errors for chord and curved meshes = {error_by_geometry[0]:.3e}, {error_by_geometry[1]:.3e}")
    assert error_by_geometry[1] < 5e-8 and error_by_geometry[1] < error_by_geometry[0] / 50
