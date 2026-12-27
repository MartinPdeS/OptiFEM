"""Convergence of the scalar LP01 index on fitted quadratic fibers."""

from dataclasses import dataclass
from math import hypot, isfinite, pi, sqrt
from numbers import Integral, Real

import numpy as np

from .engineering import lp01_index
from .fitted_fiber import FiberFit, fitted_fiber_mesh
from .solvers import solve_modes


@dataclass(frozen=True)
class LP01Step:
    """One completed eigenproblem. Index changes are absolute differences."""

    resolution: int
    cells: int
    nodes: int
    core_error_bound: float
    outer_error_bound: float
    effective_index: float
    overlap: float
    guided: bool
    index_change: float | None
    reference_error: float
    consecutive_passes: int


@dataclass(frozen=True)
class LP01Result:
    """History and last solved field, even when the requested accuracy failed."""

    status: str
    message: str
    reference_index: float
    history: tuple[LP01Step, ...]
    fit: FiberFit | None
    field: np.ndarray | None

    @property
    def converged(self) -> bool:
        return self.status == "converged"


def _match(fit, fields, radial_frequency):
    """Match the nodeless core profile using a consistent mass inner product."""
    space = fit.space
    nodes = np.unique(space.cells[fit.core_cells])
    argument = radial_frequency * np.hypot(*space.points[nodes].T)
    # J0(x) = sum (-x²/4)^k / (k!)². For the LP01 root x <= 2.405,
    # the first omitted term after k=14 has magnitude below 2e-22.
    z = -0.25 * argument**2
    values = np.ones_like(z)
    for k in range(14, 0, -1):
        values = 1 + z * values / (k * k)
    target = np.zeros(len(space.points))
    target[nodes] = values
    mass = space.mass(coefficient=fit.core_cells.astype(float))
    norm = target @ (mass @ target)
    products = mass @ fields
    energies = (fields * products).sum(axis=0)
    if not norm > 0 or not np.all(energies > 0):
        raise ValueError("Invalid modal norm on the fiber core.")
    signed = (target @ products) / np.sqrt(norm * energies)
    if not np.all(np.isfinite(signed)) or np.any(abs(signed) > 1 + 1e-10):
        raise ValueError("Invalid core overlap with the LP01 profile.")
    candidate = int(np.argmax(abs(signed)))
    field = fields[:, candidate] * (-1 if signed[candidate] < 0 else 1)
    field.flags.writeable = False
    return candidate, min(1.0, float(abs(signed[candidate]))), field


def solve_lp01_adaptive(
    *,
    core_radius: float,
    outer_radius: float,
    wavelength: float,
    aperture: float,
    cladding: float,
    max_deviation: float,
    atol: float = 1e-6,
    rtol: float = 0.0,
    min_resolution: int = 3,
    max_iterations: int = 5,
    max_cells: int = 100_000,
    consecutive: int = 2,
    minimum_overlap: float = 0.99,
) -> LP01Result:
    """Refine the step-index fiber until both index comparisons pass.

    Lengths are in metres. The scalar, real-index model assumes 1 <= V <= 4.
    Require consecutive acceptable changes and agreement with the infinite
    cladding LP01 reference to atol + rtol * reference_index. Each step
    doubles the previous fitted core resolution. Always inspect status.
    """
    physical = (core_radius, outer_radius, wavelength, aperture, cladding, max_deviation)
    if any(isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x) or x <= 0 for x in physical) or outer_radius <= core_radius:
        raise ValueError("Use finite positive optical inputs with outer_radius > core_radius.")
    if any(isinstance(x, bool) or not isinstance(x, Integral) or x < 1 for x in (min_resolution, max_iterations, max_cells, consecutive)) or min_resolution < 2:
        raise ValueError("Use positive integer budgets, consecutive checks and min_resolution >= 2.")
    if any(isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x) or x < 0 for x in (atol, rtol, minimum_overlap)) or not 0 < minimum_overlap <= 1 or not (atol or rtol):
        raise ValueError("Use nonnegative tolerances with at least one positive and minimum_overlap in (0, 1].")
    core_radius, outer_radius, wavelength, aperture, cladding, max_deviation = map(float, physical)
    core = hypot(aperture, cladding)
    reference = lp01_index(radius=core_radius, wavelength=wavelength, aperture=aperture, cladding=cladding)
    if not cladding < reference < core:
        raise ValueError("Core contrast is too small to resolve the guided index.")
    radial_frequency = 2 * pi * sqrt((core - reference) * (core + reference)) / wavelength
    tolerance = float(atol) + float(rtol) * reference
    if not isfinite(tolerance) or tolerance < 64 * np.finfo(float).eps * reference:
        raise ValueError("Choose a finite tolerance above binary64 roundoff for the effective index.")
    history = []
    fit = field = None

    def finish(status, message):
        return LP01Result(status, message, reference, tuple(history), fit, field)

    resolution = int(min_resolution)
    for _ in range(max_iterations):
        try:
            mesh = fitted_fiber_mesh(core_radius=core_radius, outer_radius=outer_radius, max_deviation=max_deviation, order=2, min_resolution=resolution, max_cells=max_cells)
        except (ValueError, RuntimeError, OverflowError) as error:
            message = str(error)
            if "max_cells" in message or "indexing limit" in message:
                return finish("budget_reached", message)
            return finish("mesh_failed", message)
        try:
            indices, fields = solve_modes(space=mesh.space, wavelength=wavelength, refractive_index=np.where(mesh.core_cells, core, cladding), count=2)
            candidate, overlap, mode = _match(mesh, fields, radial_frequency)
            index = float(indices[candidate])
            if not isfinite(index):
                raise ValueError("Nonfinite modal index.")
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as error:
            return finish("solver_failed", str(error))

        fit, field = mesh, mode
        guided = bool(cladding < index < core)
        change = abs(index - history[-1].effective_index) if history else None
        error = abs(index - reference)
        passes = history[-1].consecutive_passes + 1 if guided and overlap >= minimum_overlap and change is not None and max(change, error) <= tolerance else 0
        history.append(LP01Step(mesh.resolution, len(mesh.space.cells), len(mesh.space.points), mesh.core_error_bound, mesh.outer_error_bound, index, overlap, guided, change, error, passes))
        if not guided or overlap < minimum_overlap:
            return finish("mode_unresolved", f"At resolution {mesh.resolution}, index {index:.9g} and core overlap {overlap:.6g} do not identify a guided LP01 mode. Check cladding extent and initial resolution.")
        if passes >= consecutive:
            return finish("converged", "Index changes and infinite-cladding reference discrepancies met the target.")
        resolution = 2 * mesh.resolution
    return finish("target_not_reached", "Iteration limit reached. Check the history for discretization error and enlarge the cladding if the reference discrepancy persists.")
