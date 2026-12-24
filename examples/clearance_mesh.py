"""Resolve a 200 nm electrode clearance inside a dielectric block."""

import numpy as np
import OptiFEM as fem

with fem.CAD(unit=1e-6) as cad:
    dielectric = cad.occ.addBox(0, 0, 0, 2, 1, 1)
    left = cad.occ.addBox(0.2, 0.25, 0.25, 0.7, 0.5, 0.5)
    right = cad.occ.addBox(1.1, 0.25, 0.25, 0.7, 0.5, 0.5)
    regions = {"oxide": [dielectric], "bias": [left], "ground": [right]}
    mesh = cad.mesh(regions=regions, spacing=0.25, gap_intervals=3, minimum_quality=0.05)
    print("Detected gaps (µm)", cad.detected_gaps)
    print("Worst signed inverse condition number", cad.minimum_quality)

volumes = np.bincount(mesh.cell_labels, weights=mesh.measures) * 1e18
for name, exact in [("oxide", 1.65), ("bias", 0.175), ("ground", 0.175)]:
    volume = volumes[mesh.region_names.index(name)]
    print(name, volume, "µm³")
    np.testing.assert_allclose(volume, exact, atol=1e-10, rtol=0)
