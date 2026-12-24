"""Measure transfer preparation, application and power conservation on nonnested tetrahedra."""

from time import perf_counter
import numpy as np
import OptiFEM as fem

for size in (12, 18, 24):
    coarse = fem.box_mesh(size=(1, 1, 1), shape=(size,) * 3)
    fine = fem.box_mesh(size=(1, 1, 1), shape=(size + 5,) * 3)
    source = 1 + fine.points[:, 0]  # W/m³
    setup = []
    application = []
    for repeat in range(3):
        start = perf_counter()
        mapping = fem.FieldTransfer(source=coarse, target=fine)
        setup.append(perf_counter() - start)
        start = perf_counter()
        density = mapping.conservative_density(values=source)
        application.append(perf_counter() - start)
        np.testing.assert_allclose(coarse.integral_weights() @ density, 1.5, atol=1e-12, rtol=0)
    print(len(coarse.cells), "source tetrahedra,", len(source), "query points, median setup and application (s)", np.median(setup), np.median(application))
