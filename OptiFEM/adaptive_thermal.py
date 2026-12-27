"""Steady conduction with residual marking and temperature convergence checks."""

from dataclasses import dataclass
from math import isfinite, sqrt
from numbers import Integral, Real

import numpy as np

from .mesh_checks import validate_mesh
from .multiphysics import StaticField, ThermalSolver
from .thermal_refinement import _refine_scores, _values, thermal_indicators


@dataclass(frozen=True)
class ThermalIteration:
    """Temperatures in K and heat rates in W (W/m in a planar section)."""

    cells: int
    nodes: int
    mean: float
    peak: float
    change: float | None
    reference_error: float | None
    indicator: float
    heat_input: float
    heat_removed: float
    free_residual: float
    consecutive_passes: int
    marked: int
    budget_limited: bool


@dataclass(frozen=True)
class ThermalResult:
    """Last solved field, matching source densities and iteration history."""

    status: str
    message: str
    history: tuple[ThermalIteration, ...]
    field: StaticField | None
    source: np.ndarray | None

    @property
    def converged(self) -> bool:
        return self.status == "converged"


def solve_thermal_adaptive(
    *,
    mesh,
    conductivity,
    source,
    wall_temperature,
    atol,
    rtol=0.0,
    quantity="mean",
    reference=None,
    indicator_ratio=0.5,
    consecutive=2,
    fraction=0.5,
    max_iterations=10,
    max_cells=100000,
    max_nodes=100000,
    intersections=False,
) -> ThermalResult:
    """Solve steady conduction on successively refined linear simplices.

    Conductivity in W/(m K) and source density in W/m³ are constant or
    per initial cell. Prescribe every exterior temperature in K by a scalar
    or a function of boundary coordinates in metres (N, dimension).
    Monitor the domain mean or nodal peak. Success requires consecutive
    changes within atol (K) plus rtol times the current absolute temperature,
    agreement with an optional reference and a reduction of the residual
    indicator. This stopping test gives no guaranteed temperature error bound.
    Use intersections=True for untrusted or imported initial meshes.
    """
    if mesh.order != 1 or mesh.points.shape[1] not in (2, 3):
        raise ValueError("Expected a linear triangle or tetrahedron mesh.")
    if quantity not in ("mean", "peak"):
        raise ValueError("Choose mean or peak temperature.")
    if any(isinstance(x, bool) or not isinstance(x, Integral) or x < 1 for x in (consecutive, max_iterations, max_cells, max_nodes)):
        raise ValueError("Use positive integer iteration, cell, node and consecutive check limits.")
    if any(isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x) or x < 0 for x in (atol, rtol, indicator_ratio, fraction)) or not (atol or rtol) or not 0 < indicator_ratio < 1 or not 0 < fraction <= 1:
        raise ValueError("Use nonnegative tolerances with at least one positive, indicator_ratio in (0,1) and fraction in (0,1].")
    if reference is not None and (isinstance(reference, bool) or not isinstance(reference, Real) or not isfinite(reference) or reference < 0):
        raise ValueError("Expected a finite nonnegative reference temperature in K.")
    if not callable(wall_temperature) and np.ndim(wall_temperature):
        raise ValueError("Use a scalar wall temperature or a function of boundary coordinates.")
    k = _values(conductivity, len(mesh.cells), "conductivity")
    f = _values(source, len(mesh.cells), "source")
    if np.any(k <= 0):
        raise ValueError("Expected positive thermal conductivity.")
    history = []
    field = last_source = None

    def finish(status, message):
        return ThermalResult(status, message, tuple(history), field, last_source)

    if len(mesh.cells) > max_cells or len(mesh.points) > max_nodes:
        return finish("budget_reached", "Initial mesh exceeds max_cells or max_nodes.")
    initial = validate_mesh(points=mesh.points, cells=mesh.cells, intersections=intersections)
    for iteration in range(max_iterations):
        wall = np.unique(mesh.boundary_facets)
        prescribed = wall_temperature(mesh.points[wall]) if callable(wall_temperature) else wall_temperature
        values = _values(prescribed, len(wall), "wall temperatures")
        solver = ThermalSolver(mesh=mesh, conductivity=k)
        solver.set_fixed_nodes(nodes=wall, value=values)
        solver.add_heat_source(power_density=f)
        try:
            solution = solver.solve()
            mean = float(mesh.measures @ solution.cell_values / mesh.measures.sum())
            peak = float(solution.temperature.max())
            heat = float(mesh.measures @ f)
            removed = -float(solution.reactions.sum())
            if not all(map(isfinite, (mean, peak, heat, removed, solution.residual))) or solution.temperature.min() < 0:
                return finish("solver_failed", "Nonfinite solution or negative absolute temperature. Check cooling loads and wall data.")
        except (ValueError, ArithmeticError, RuntimeError) as error:
            return finish("solver_failed", str(error))

        temperature = mean if quantity == "mean" else peak
        change = abs(temperature - getattr(history[-1], quantity)) if history else None
        discrepancy = abs(temperature - reference) if reference is not None else None
        tolerance = float(atol) + float(rtol) * temperature
        if not isfinite(tolerance):
            raise ValueError("Temperature tolerance overflow. Check atol and rtol.")
        acceptable = change is not None and change <= tolerance and (discrepancy is None or discrepancy <= tolerance)
        final = iteration + 1 == max_iterations
        exhausted = len(mesh.cells) >= max_cells or len(mesh.points) >= max_nodes
        try:
            scores = thermal_indicators(mesh=mesh, temperature=solution.temperature, conductivity=k, source=f)
            indicator = sqrt(float(scores.sum()))
            if not isfinite(indicator):
                raise ValueError("Nonfinite residual norm. Check conductivity and loads.")
            passes = history[-1].consecutive_passes + 1 if acceptable and indicator <= indicator_ratio * history[0].indicator else 0
        except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as error:
            return finish("refinement_failed", str(error))

        field, last_source = solution, f
        # The marker predicts conformity splits before constructing a mesh.
        # Retain this completed solve even if construction fails.
        marked = 0
        limited = bool(exhausted and not final and passes < consecutive)
        failure = None
        if not final and not exhausted and passes < consecutive:
            try:
                step = _refine_scores(mesh=mesh, scores=scores, fraction=fraction, max_cells=max_cells, max_nodes=max_nodes)
                marked = len(step.marked)
                limited = step.budget_limited
            except (ValueError, ArithmeticError, RuntimeError) as error:
                failure = str(error)
        history.append(ThermalIteration(len(mesh.cells), len(mesh.points), mean, peak, change, discrepancy, indicator, heat, removed, solution.residual, passes, marked, limited))
        if failure is not None:
            return finish("refinement_failed", failure)
        if passes >= consecutive:
            return finish("converged", "Temperature and residual reduction checks passed.")
        if final:
            return finish("target_not_reached", "Solve limit reached before the requested consecutive checks passed.")
        if limited and not marked:
            return finish("budget_reached", "The next conforming refinement exceeds max_nodes or max_cells.")
        if not marked or len(step.space.cells) <= len(mesh.cells):
            return finish("stagnated", "No further residual-driven refinement. Check boundary data and verify the field independently.")
        mesh = step.space
        try:
            validate_mesh(points=mesh.points, cells=mesh.cells, expected_measure=initial["measure"], intersections=False)
        except ValueError as error:
            return finish("refinement_failed", str(error))
        k, f = k[mesh.parent_cells], f[mesh.parent_cells]
        f.flags.writeable = False
