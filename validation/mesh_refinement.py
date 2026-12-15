"""Compare local refinement and element quality on the layered sample."""

from pathlib import Path
import runpy
import numpy as np

example = Path(__file__).resolve().parents[1] / "examples" / "structured_sample.py"
sample = runpy.run_path(str(example))["sample"]
for spacing in (None, 0.1e-3, 0.05e-3):
    if spacing is not None:
        sample.refine_region(name="Absorber", resolution=spacing)
    for passes in (0, 1):
        space = sample.mesh(resolution=0.6e-3, workers=4, optimize=passes)
        volume = space.measures[space.cell_labels == space.region_names.index("Absorber")].sum()
        error = abs(volume / (4 * np.pi * (0.65e-3) ** 3 / 3) - 1)
        np.testing.assert_allclose(space.measures.sum(), 500e-9, atol=0, rtol=1e-10)
        np.testing.assert_allclose(space.boundary_measures.sum(), 400e-6, atol=0, rtol=1e-10)
        print(f"Spacing {spacing or 'automatic'}, passes {passes}, absorber error {error:.3%}", space.quality_report())
