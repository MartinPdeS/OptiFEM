"""Use the same heater and heat-storage plugins at steady state and during startup."""

import numpy as np
from OptiFEM.workflows import PhysicsBlock, connect_physics

bias = 2.0  # V
resistance = 10.0  # ohm at ambient
coefficient = 0.004  # 1/K
conductance = 0.02  # W/K
capacity = 0.01  # J/K


def joule(current, previous, time, dt):
    """Fixed bias with temperature-dependent resistance."""
    return bias**2 / (resistance * (1 + coefficient * current["rise"]))


def storage(current, previous, time, dt):
    """Implicit Euler thermal balance, with no storage term at steady state."""
    rate = capacity / dt if dt is not None else 0.0
    return (rate * previous["state"] + current["load"]) / (conductance + rate)


blocks = {
    "heater": PhysicsBlock(joule, "W", {"rise": "K"}),
    "arm": PhysicsBlock(storage, "K", {"load": "W"}),
}
system = connect_physics(blocks=blocks, links={"heater": {"rise": "arm"}, "arm": {"load": "heater"}})
cold = {"heater": 0.0, "arm": 0.0}
steady = system.solve(initial=cold, method="newton", rtol=1e-10)
expected = (np.sqrt(1 + 4 * coefficient * bias**2 / (conductance * resistance)) - 1) / (2 * coefficient)
np.testing.assert_allclose(steady.fields["arm"], expected, rtol=1e-8)
print("Steady temperature rise (K)", float(steady.fields["arm"]))
startup = system.evolve(initial=cold, duration=2, step=0.1, tolerance=0.001, method="newton")
print("Temperature rise at 2 s (K)", float(startup[-1].fields["arm"]))
assert 0 < startup[-1].fields["arm"] < expected
