"""Resonance convergence for a closed, radially layered scalar annulus."""

from dataclasses import dataclass
from math import isfinite, pi
from numbers import Integral, Real

import numpy as np

from .materials import Material


@dataclass(frozen=True)
class RingLevel:
    elements: int
    dofs: int
    wavelength_nm: float
    change_nm: float | None
    estimate_nm: float | None
    overlap: float | None
    relative_gap: float
    residual: float
    dispersion_defect_nm: float
    consecutive_passes: int


@dataclass(frozen=True)
class RingResult:
    """Last completed radial solve, including the two zero wall values."""

    status: str
    message: str
    history: tuple[RingLevel, ...]
    radii: np.ndarray | None
    field: np.ndarray | None

    @property
    def converged(self):
        return self.status == "converged"

    @property
    def wavelength_nm(self):
        return self.history[-1].wavelength_nm if self.history else None


def _assemble(radii, count, m):
    # Normalize by outer radius. The stiffness is dimensionless and
    # eigenvalues of the inverse pencil are squared reduced wavelengths.
    nodes = np.r_[radii[0], np.concatenate([np.linspace(a, b, 2 * count + 1)[1:] for a, b in zip(radii, radii[1:])])]
    if np.min(np.diff(nodes)) <= 64 * np.finfo(float).eps * radii[-1]:
        raise ValueError("Radial spacing is unresolved. Reduce refinement or separate layers.")
    grid = nodes[::2] / radii[-1]
    h = np.diff(grid)
    cells = 2 * np.arange(len(h))[:, None] + np.arange(3)
    stiffness = np.zeros((len(nodes), len(nodes)))
    mass = np.zeros((len(h), 3, 3))
    roots, weights = np.polynomial.legendre.leggauss(8)
    for x, weight in zip(roots, weights):
        basis = np.array([x * (x - 1) / 2, 1 - x**2, x * (x + 1) / 2])
        derivative = np.array([2 * x - 1, -4 * x, 2 * x + 1])
        radius = grid[:-1] + (x + 1) * h / 2
        dv = h * weight / 2
        shape = np.outer(basis, basis)
        mass += (dv * radius)[:, None, None] * shape
        local = (dv * radius / h**2)[:, None, None] * np.outer(derivative, derivative)
        local += (dv * m**2 / radius)[:, None, None] * shape
        np.add.at(stiffness, (cells[:, :, None], cells[:, None, :]), local)
    return nodes, cells, stiffness[1:-1, 1:-1], mass


def _spectrum(nodes, cells, stiffness, mass, indices, count, radial_order, bracket, tolerance):
    # Cholesky-reduce once per mesh, keeping the mass on the variable
    # side so that only the optical terms change during dispersion solves.
    inverse = np.linalg.inv(np.linalg.cholesky(stiffness))
    scale = 2 * pi * nodes[-1] * 1e9

    def pencil(n):
        weighted = np.zeros((len(nodes), len(nodes)))
        np.add.at(weighted, (cells[:, :, None], cells[:, None, :]), mass * np.repeat(n**2, count)[:, None, None])
        matrix = weighted[1:-1, 1:-1]
        return matrix, inverse @ matrix @ inverse.T

    target = -radial_order
    if bracket is None:
        matrix, reduced = pencil(indices)
        trial = None
    else:

        def evaluate(wavelength):
            n = np.asarray([model(wavelength=wavelength * 1e-9) for model in indices])
            if not np.all(np.isfinite(n) & (n.real > 0) & (n.imag == 0)):
                raise ValueError("Dispersion requires finite, positive lossless refractive indices.")
            return n.real / wavelength, pencil(n.real)

        low, high = bracket
        left, (_, lower) = evaluate(low)
        right, (_, upper) = evaluate(high)
        if np.any(left <= right) or scale**2 * np.linalg.eigvalsh(lower)[target] <= low**2 or scale**2 * np.linalg.eigvalsh(upper)[target] >= high**2:
            raise ValueError("The chosen radial mode must cross inside bracket_nm with decreasing n / wavelength.")
        for _ in range(64):
            trial = (low + high) / 2
            ratio, (matrix, reduced) = evaluate(trial)
            if np.any(ratio > left) or np.any(ratio < right):
                raise ValueError("Nonmonotone dispersion. Narrow bracket_nm to a normal branch.")
            value = np.linalg.eigvalsh(reduced)[target]
            defect = scale * np.sqrt(value) - trial
            if abs(defect) <= tolerance / 100 and high - low <= tolerance / 50:
                break
            if defect > 0:
                low, left = trial, ratio
            else:
                high, right = trial, ratio
        else:
            raise ValueError("Could not resolve the dispersive wavelength within the requested tolerance.")

    spectrum, modes = np.linalg.eigh(reduced)
    value = spectrum[target]
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Nonpositive or unresolved radial eigenvalue.")
    wavelength = float(scale * np.sqrt(value))
    neighbors = [spectrum[target - 1]]
    if radial_order > 1:
        neighbors.append(spectrum[target + 1])
    gap = min(abs(1 - v / value) for v in neighbors)
    if not 0 < wavelength < np.inf or not isfinite(gap):
        raise ValueError("Invalid radial wavelength or spectral gap.")
    vector = inverse.T @ modes[:, target]
    lhs = stiffness @ vector
    rhs = matrix @ vector / value
    residual = float(np.linalg.norm(lhs - rhs) / (np.linalg.norm(lhs) + np.linalg.norm(rhs)))
    return wavelength, np.pad(vector, 1), float(gap), residual, abs(wavelength - trial) if trial is not None else 0.0


def _track(previous, field, cells, mass):
    # The new elements halve every old interval. Evaluate the original P2
    # polynomial at its quarter points, exactly transferring the old field.
    def inner(a, b):
        return float(np.einsum("ni,nij,nj->", a[cells], mass, b[cells]))

    norm = inner(field, field)
    if not 0 < norm < np.inf:
        raise ValueError("Invalid radial field norm.")
    field /= np.sqrt(norm)
    if previous is None:
        if field[np.argmax(abs(field))] < 0:
            field *= -1
        return None
    old = np.empty_like(field)
    old[::2] = previous
    a, b, c = previous[:-2:2], previous[1::2], previous[2::2]
    old[1::4] = (3 * a + 6 * b - c) / 8
    old[3::4] = (-a + 6 * b + 3 * c) / 8
    overlap = inner(old, field) / np.sqrt(inner(old, old))
    if not isfinite(overlap) or abs(overlap) > 1 + 1e-10:
        raise ValueError("Invalid radial overlap.")
    if overlap < 0:
        field *= -1
    return min(1.0, float(abs(overlap)))


def solve_ring_adaptive(*, radii, indices, azimuthal_order, tolerance_nm, radial_order=1, initial_intervals=4, max_iterations=7, max_dofs=1024, consecutive=2, minimum_overlap=0.99, minimum_gap=1e-8, bracket_nm=None) -> RingResult:
    """Refine a quadratic radial annulus until the selected wavelength stabilizes.

    Supply increasing interface radii in metres including both zero-field
    walls. Give one positive index per layer. For Material objects or
    callables of vacuum wavelength in metres, supply a bracket in nm.
    Radial order one denotes the longest wavelength for the fixed integer
    azimuthal order. The DOF budget includes both constrained wall nodes.
    """
    r = np.asarray(radii)
    if r.ndim != 1 or len(r) < 2 or r.dtype.kind not in "iuf" or not np.all(np.isfinite(r) & (r > 0)) or not np.all(r[1:] > r[:-1]):
        raise ValueError("Supply finite increasing positive radii in metres.")
    r = r.astype(float)
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1 for v in (radial_order, initial_intervals, max_iterations, max_dofs, consecutive)) or isinstance(azimuthal_order, bool) or not isinstance(azimuthal_order, Integral) or azimuthal_order < 0:
        raise ValueError("Use a nonnegative azimuthal order and positive integer resolution, radial order and budgets.")
    if any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) or v <= 0 for v in (tolerance_nm, minimum_overlap, minimum_gap)) or minimum_overlap > 1 or minimum_gap >= 1:
        raise ValueError("Expected positive tolerance_nm, overlap in (0,1] and relative gap in (0,1).")
    if len(indices) != len(r) - 1:
        raise ValueError("Provide one refractive index per radial layer.")
    if bracket_nm is None:
        models = np.asarray(indices)
        if models.dtype.kind not in "iuf" or models.shape != (len(r) - 1,) or not np.all(np.isfinite(models) & (models > 0)):
            raise ValueError("Supply positive real indices or specify bracket_nm for dispersion.")
        models = models.astype(float)
    else:
        limits = np.asarray(bracket_nm)
        if limits.dtype.kind not in "iuf" or limits.shape != (2,) or not 0 < limits[0] < limits[1] < np.inf:
            raise ValueError("Provide two increasing positive bounds in bracket_nm.")
        bracket_nm = tuple(map(float, limits))
        models = tuple(v if isinstance(v, Material) else Material(index=v) for v in indices)

    count = int(initial_intervals)
    if 2 * count * len(models) - 1 < radial_order + 1:
        raise ValueError("Increase initial_intervals to resolve the requested mode and its neighbor.")
    history = []
    nodes = field = None

    def finish(status, message):
        return RingResult(status, message, tuple(history), nodes, field)

    passes = 0
    for _ in range(max_iterations):
        dofs = 2 * count * len(models) + 1
        if dofs > min(max_dofs, 2048):
            return finish("budget_reached", f"Next level needs {dofs} radial nodes. Check max_dofs and the dense solver limit of 2048.")
        try:
            grid, cells, stiffness, mass = _assemble(r, count, int(azimuthal_order))
            wavelength, vector, gap, residual, defect = _spectrum(grid, cells, stiffness, mass, models, count, int(radial_order), bracket_nm, tolerance_nm)
            overlap = _track(field, vector, cells, mass)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
            return finish("solver_failed", str(error))
        nodes, field = grid, vector
        nodes.flags.writeable = field.flags.writeable = False
        change = abs(wavelength - history[-1].wavelength_nm) if history else None
        estimate = change / 15 if change is not None else None
        unresolved = gap < minimum_gap or (overlap is not None and overlap < minimum_overlap)
        inaccurate = not isfinite(residual) or residual > 1e-8 or defect > tolerance_nm / 100 or tolerance_nm < 256 * np.finfo(float).eps * wavelength
        passes = passes + 1 if not unresolved and not inaccurate and change is not None and change + defect + history[-1].dispersion_defect_nm <= tolerance_nm else 0
        history.append(RingLevel(len(cells), dofs, wavelength, change, estimate, overlap, gap, residual, defect, passes))
        if inaccurate:
            return finish("solver_failed", "The algebraic solve or dispersion root is insufficiently resolved.")
        if unresolved:
            return finish("mode_unresolved", "Radial overlap or spectral separation is insufficient. Review the initial grid and modal branch.")
        if passes >= consecutive:
            return finish("converged", "Consecutive resonance changes meet tolerance_nm for this closed annulus.")
        count *= 2
    return finish("target_not_reached", "Reached max_iterations without enough consecutive passing comparisons.")
