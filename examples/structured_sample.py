"""Generate the layered MomentRT sample with all input lengths in meters."""

import numpy as np
from OptiFEM import Sample

sample = Sample(size=(10e-3, 10e-3, 5e-3), origin=(-5e-3, -5e-3, 0))
sample.add_layer(name="Epidermis", thickness=0.2e-3)
sample.add_layer(name="Papillary layer", thickness=0.8e-3)
sample.add_layer(name="Reticular layer", thickness=2e-3)
sample.add_sphere(name="Absorber", center=(-1.3e-3, 0, 1.8e-3), radius=0.65e-3)
sample.add_sphere(name="Scatterer", center=(1.5e-3, 0, 2.5e-3), radius=0.5e-3)
sample.add_box(name="Block", origin=(-4e-3, -1.25e-3, 3.3e-3), size=(1.5e-3, 2.5e-3, 0.9e-3))

space = sample.mesh(resolution=0.6e-3)
volumes = np.bincount(space.cell_labels, weights=space.measures, minlength=len(space.region_names))
print(f"{len(space.points)} nodes, {len(space.cells)} tetrahedra")
for name, volume in zip(space.region_names, volumes):
    print(f"{name}: {volume * 1e9:.4f} mm³")
entrance = space.face_indices(name="z_min")
print(f"Entrance area: {space.boundary_measures[entrance].sum() * 1e6:.2f} mm²")
