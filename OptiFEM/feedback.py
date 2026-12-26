"""Self-consistent DC heating on a common finite element mesh."""

from copy import copy
from dataclasses import dataclass
import numpy as np
from .multiphysics import CurrentSolver, ThermalSolver, StaticField
from ._native import ConvergenceError


@dataclass(frozen=True)
class ElectrothermalResult:
    """DC and thermal solutions with successive maximum temperature defects in K."""

    current: StaticField
    temperature: StaticField
    defects: tuple[float, ...]


def electrothermal(*, electrical: CurrentSolver, thermal: ThermalSolver, resistivity_slope, reference=293.15, tolerance=1e-4, iterations=40, relaxation=0.65, backend=None, precision="float64") -> ElectrothermalResult:
    """Iterate temperature-dependent resistivity and Joule heat on a fixed mesh.

    Parameters
    ----------
    electrical, thermal
        Configured solvers sharing one space. Supply only external heat to
        the thermal solver. Neither input solver is modified.
    resistivity_slope : float or array of shape (cells,)
        Fractional change in resistivity per kelvin, evaluated at cell means.
    reference : float
        Reference temperature in kelvin for the supplied DC conductivity.
    tolerance : float
        Maximum unrelaxed cell temperature defect in kelvin.
    iterations : int
        Maximum number of paired solves.
    relaxation : float
        Fraction of the temperature update applied, in (0, 1].
    backend, precision
        Linear solver options as in CurrentSolver.solve.

    Returns
    -------
    ElectrothermalResult
        Last paired solution and defect history. Raises RuntimeError on
        nonconvergence. The linear resistivity law must remain positive.
    """
    if not isinstance(electrical, CurrentSolver) or not isinstance(thermal, ThermalSolver) or electrical.space is not thermal.space:
        raise ValueError("Use current and thermal solvers on the same space")
    slope = np.broadcast_to(np.asarray(resistivity_slope, dtype=float), electrical.coefficient.shape)
    if not np.isfinite(slope).all() or not np.isfinite([reference, tolerance, relaxation]).all() or reference <= 0 or tolerance <= 0 or not 0 < relaxation <= 1 or type(iterations) is not int or iterations < 1:
        raise ValueError("Invalid resistivity law or iteration controls")
    dc = copy(electrical)
    heat = copy(thermal)
    previous = np.full(slope.shape, reference, dtype=float)
    defects = []
    for _ in range(iterations):
        ratio = 1 + slope * (previous - reference)
        if not np.all(np.isfinite(ratio) & (ratio > 0)):
            raise ValueError("Resistivity became nonpositive or nonfinite")
        dc.coefficient = electrical.coefficient / ratio
        current = dc.solve(backend=backend, precision=precision, reuse=True)
        heat.source = thermal.source + current.joule_heating
        temperature = heat.solve(backend=backend, precision=precision, reuse=True)
        change = temperature.cell_values - previous
        defects.append(float(np.max(abs(change))))
        if defects[-1] <= tolerance:
            return ElectrothermalResult(current, temperature, tuple(defects))
        previous += relaxation * change
    raise ConvergenceError(f"Electrothermal feedback failed to converge in {iterations} steps (defect {defects[-1]:.3g} K)")
