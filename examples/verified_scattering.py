"""Check scattering from a dielectric cube with 400 nm sides."""

import numpy as np
import OptiFEM as fem


def dielectric(*, points):
    """Return relative permittivity at cell centers in metres."""
    return np.where(np.max(abs(points), axis=1) < 200e-9, (1.15 + 0.02j) ** 2, 1.0)


study = fem.verify_scattering(size=[400e-9] * 3, spacing=200e-9, wavelength=1.5e-6, pml_depth=400e-9, material=dielectric, tolerance=0.05, max_cells=26000, workers=2, solver="fgmres", levels=3)
for row in study["history"]:
    print(row["check"], row["cells"], "scattering (m²)", row["areas"][0], "balance defect (m²)", row["balance"], row["passed"], flush=True)
print(study["reason"])
