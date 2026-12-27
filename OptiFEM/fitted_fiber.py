"""Automatic angular resolution for the concentric native fiber mesh."""

from dataclasses import dataclass
from math import ceil, expm1, isfinite, log, pi, sin, sqrt
from numbers import Integral, Real

import numpy as np

from .meshes import fiber_mesh
from .space import FunctionSpace


@dataclass(frozen=True)
class FiberFit:
    """A fitted space, material mask and continuous radial error bounds in metres."""

    space: FunctionSpace
    resolution: int
    core_cells: np.ndarray
    core_error_bound: float
    outer_error_bound: float


def _radial_bound(points, edges, radius):
    # Normalize before computing |p(t)|² - 1 for -1 <= t <= 1.
    # This includes the extrema between the interpolation nodes.
    a, b = points[edges[:, :2]].transpose(1, 0, 2) / radius
    chord = (a + b) / 2
    v = (b - a) / 2

    def dot(x, y):
        return np.einsum("ij,ij->i", x, y)

    if edges.shape[1] == 2:
        # Even part is affine in t².
        constant = dot(chord, chord) - 1
        residual = np.maximum(abs(constant), abs(constant + dot(v, v))) + 2 * abs(dot(chord, v))
    else:
        # p = u + vt + wt². Keep the cancelling quartic and quadratic
        # terms together since max |t⁴ - t²| = 1/4 on the whole edge.
        u = points[edges[:, 2]] / radius
        w = chord - u
        quartic = dot(w, w)
        residual = abs(dot(u, u) - 1) + 2 * abs(dot(u, v)) + abs(dot(v, v) + 2 * dot(u, w) + quartic) + 2 * abs(dot(v, w)) + quartic / 4
    # Unit-scale arithmetic, with allowance for division and accumulation.
    bound = float(residual.max()) + 64 * np.finfo(float).eps
    if not 0 <= bound < 1:
        raise ValueError("Invalid circular edge geometry.")
    return float(radius * bound / (1 + sqrt(1 - bound)))


def _interface(space, core_cells, radius, count):
    # Extract the core-side interface from the actual cell connectivity.
    cells = space.cells[core_cells]
    on_circle = abs(np.hypot(*space.points.T) / radius - 1) <= 32 * np.finfo(float).eps
    edges = []
    for i in range(3):
        j = (i + 1) % 3
        mask = on_circle[cells[:, i]] & on_circle[cells[:, j]]
        columns = [i, j, 3 + i] if space.order == 2 else [i, j]
        edges.append(cells[mask][:, columns])
    result = np.concatenate(edges)
    if len(result) != count or len(space.boundary_facets) != count:
        raise ValueError("Could not identify both complete fiber circles.")
    return result


def fitted_fiber_mesh(*, core_radius: float, outer_radius: float, max_deviation: float, order: int = 2, min_resolution: int = 2, max_cells: int = 2_000_000) -> FiberFit:
    """Fit the core and exterior circles within one radial tolerance in metres.

    The native mesher uses eight angular segments per core radial interval.
    Increase min_resolution for physics requirements. The geometric tolerance
    alone does not control field error. Fail before allocation if the triangle
    budget cannot accommodate the requested geometry.
    """
    lengths = (core_radius, outer_radius, max_deviation)
    if any(isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x) or x <= 0 for x in lengths):
        raise ValueError("Expected finite positive radii and max_deviation in metres.")
    core, outer, tolerance = map(float, lengths)
    if not 0 < core < outer or not isfinite(outer / core):
        raise ValueError("Require 0 < core_radius < outer_radius and finite radius ratio.")
    if any(isinstance(x, bool) or not isinstance(x, Integral) for x in (order, min_resolution, max_cells)) or order not in (1, 2) or min_resolution < 2 or max_cells < 1:
        raise ValueError("Expected integer order 1 or 2, min_resolution >= 2 and a positive integer max_cells.")
    if tolerance <= 128 * np.finfo(float).eps * outer:
        raise ValueError("max_deviation is too small for reliable binary64 fitting at this radius.")
    max_cells = int(max_cells)
    max_vertices = np.iinfo(np.int32).max // (72 if order == 2 else 18)
    ratio = log(outer / core)
    resolution = int(min_resolution)
    while True:
        # Mirror Space::fiber ring counts and its native indexing limit.
        if 8 * resolution**2 > max_cells:
            raise ValueError(f"Fiber resolution {resolution} exceeds max_cells={max_cells}. Increase the budget or relax the fit.")
        if 4 * resolution**2 >= max_vertices:
            raise ValueError("Fiber resolution exceeds the native indexing limit.")
        layers = ceil(ratio * resolution)
        count = 8 * resolution * (resolution + 2 * layers)
        if count > max_cells:
            raise ValueError(f"Fiber resolution {resolution} needs {count} triangles, exceeding max_cells={max_cells}.")
        if 1 + count // 2 + 4 * resolution > max_vertices:
            raise ValueError("Fiber vertex count exceeds the native indexing limit.")
        sagitta = 2 * sin(pi / (16 * resolution)) ** 2
        deviation = sagitta if order == 1 else (sagitta**2 / 4) / (1 + sqrt(1 - sagitta**2 / 4))
        # Staggered rings need space for the chord to clear the preceding
        # ring, including when a very thin cladding has just one layer.
        if outer * (deviation + 128 * np.finfo(float).eps) <= tolerance and 2 * sagitta < -expm1(-ratio / layers):
            break
        resolution += 1

    space = fiber_mesh(core_radius=core, outer_radius=outer, resolution=resolution, order=int(order))
    if len(space.cells) != count or not np.all(np.isfinite(space.measures) & (space.measures > 0)):
        raise ValueError("Unexpected fiber triangle count or invalid element area.")
    radii = np.hypot(*space.points.T)
    core_cells = (radii[space.cells[:, :3]] <= core * (1 + 32 * np.finfo(float).eps)).all(axis=1)
    if core_cells.sum() != 8 * resolution**2:
        raise ValueError("Could not separate the core and cladding. Check the radial gap.")
    core_cells.flags.writeable = False
    interface = _interface(space, core_cells, core, 8 * resolution)
    core_error = _radial_bound(space.points, interface, core)
    outer_error = _radial_bound(space.points, space.boundary_facets, outer)
    if max(core_error, outer_error) > tolerance:
        raise ValueError("Measured radial error bound exceeds max_deviation. Increase min_resolution.")
    return FiberFit(space, resolution, core_cells, core_error, outer_error)
