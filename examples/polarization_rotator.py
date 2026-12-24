"""Design a single ideal wave plate for 1400–1700 nm at a 45 degree fast axis."""

import numpy as np
from OptiFEM.laboratory import run_experiment

for tolerance in (0, 50, 100, 200):  # nm
    study = run_experiment(study="waveplate", parameters=dict(tolerance=tolerance))
    target = study["polarization"]["optimum"]
    candidate = run_experiment(study="waveplate", parameters=dict(thickness=target, tolerance=tolerance))
    matrices = np.asarray(candidate["polarization"]["mueller"])
    output = matrices @ np.array([1, 1, 0, 0])  # unit horizontal input
    converted = (output[:, 0] - output[:, 1]) / 2
    print(tolerance, "nm tolerance, selected thickness (µm)", target, "worst nominal conversion (%)", 100 * min(converted))
    np.testing.assert_allclose(output[:, 0], 1, rtol=0, atol=1e-14)
    np.testing.assert_allclose(100 * min(converted), candidate["metrics"]["Worst conversion (%)"], rtol=1e-13)
