"""Transfer explicit PackLab RSA spheres to fitted tetrahedra and MomentRT."""

import numpy as np
from PackLab import monte_carlo, samplers
from PackLab.units import ureg
import MomentRT as rt
import OptiFEM as fem

length = 2 * ureg.micrometer
domain = monte_carlo.PackingDomain(length_x=length, length_y=length, length_z=length, use_periodic_boundaries=False)
sampler = samplers.UniformRadiusSampler(minimum_radius=210 * ureg.nanometer, maximum_radius=240 * ureg.nanometer, bins=3)
options = monte_carlo.RSAOptions(random_seed=14, maximum_attempts=1000, maximum_consecutive_rejections=100, target_packing_fraction=0.018)
packing = monte_carlo.RSASimulator(domain=domain, radius_sampler=sampler, options=options).run()
sample = fem.Sample.from_packing(packing=packing)
reference = 4 * np.pi * packing.radii.to("meter").magnitude ** 3 / 3
for spacing in (100e-9, 70e-9, 50e-9):
    mesh = sample.mesh(resolution=spacing)
    volumes = np.bincount(mesh.cell_labels, weights=mesh.measures, minlength=len(reference) + 1)
    error = max(abs(volumes[1:] / reference - 1))
    print("spacing (m)", spacing, "tetrahedra", len(mesh.cells), "maximum volume error", error)
    np.testing.assert_allclose(volumes.sum(), length.to("meter").magnitude ** 3, rtol=1e-10, atol=0)
assert error < 0.06
transport = rt.TetrahedralMesh(points=mesh.points * rt.ureg.meter, tetrahedra=mesh.cells)
np.testing.assert_array_equal(transport.tetrahedra, mesh.cells)


# Rebuild the same nonperiodic scene in micron-scale OpenCASCADE units.
curved_errors = []
for segments in (10, 16, 24):
    with fem.CAD() as cad:
        regions = {"box": [cad.occ.addBox(0, 0, 0, 2, 2, 2)]}
        for i, (center, radius) in enumerate(zip(packing.positions.to("micrometer").magnitude, packing.radii.to("micrometer").magnitude)):
            regions[f"particle_{i}"] = [cad.occ.addSphere(*center, radius)]
        curved = cad.mesh(regions=regions, spacing=0.25, curvature=segments, order=2)
    volumes = np.bincount(curved.cell_labels, weights=curved.measures)
    measured = np.array([volumes[curved.region_names.index(f"particle_{i}")] for i in range(len(reference))])
    curved_errors.append(max(abs(measured / reference - 1)))
    print("curvature", segments, "quadratic tetrahedra", len(curved.cells), "maximum volume error", curved_errors[-1])
assert curved_errors[-1] < 0.003 and curved_errors[-1] < curved_errors[0]
