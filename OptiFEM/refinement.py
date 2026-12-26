"""Dyadic volume meshing and goal-weighted adaptation."""

from itertools import product
import numpy as np
from numpy.typing import ArrayLike
from .space import FunctionSpace
from .core.arrays import _real, _coefficient
from .core.tetrahedra import TetrahedralMesh


class Octree:
    """Locally refine and coarsen a rectangular domain before tetrahedralization.

    Parameters
    ----------
    size : array_like, shape (3,)
        Positive box dimensions in meters.
    origin : array_like, shape (3,)
        Minimum coordinates in meters.
    max_depth : int
        Maximum number of binary splits along each axis, up to 20.
    """

    def __init__(self, *, size: ArrayLike, origin: ArrayLike = (0, 0, 0), max_depth: int = 8):
        self._size = _real(values=size, name="size").copy()
        self._origin = _real(values=origin, name="origin").copy()
        if self._size.shape != (3,) or self._origin.shape != (3,) or np.any(self._size <= 0):
            raise ValueError("Expected three positive dimensions and an origin")
        if type(max_depth) is not int or not 1 <= max_depth <= 20:
            raise ValueError("max_depth must be between 1 and 20")
        # Double the integer lattice so every leaf and face has an exact midpoint.
        self._extent = 2 << max_depth
        self._leaves = {(0, 0, 0, self._extent)}

    @property
    def centers(self) -> np.ndarray:
        """Return leaf centers in meters, shape (L, 3), in marking order."""
        cells = np.array(sorted(self._leaves))
        return self._origin + (cells[:, :3] + cells[:, 3:] / 2) * self._size / self._extent

    @property
    def widths(self) -> np.ndarray:
        """Return leaf dimensions in meters in marking order, shape (L, 3)."""
        return np.array(sorted(self._leaves))[:, 3:] * self._size / self._extent

    def _selection(self, *, marked: ArrayLike) -> set[tuple[int, ...]]:
        """Validate a mask against the current tree."""
        mask = np.asarray(marked)
        if mask.dtype.kind != "b" or mask.shape != (len(self._leaves),):
            raise ValueError("Expected one Boolean per current leaf")
        return {leaf for leaf, keep in zip(sorted(self._leaves), mask) if keep}

    def refine(self, *, marked: ArrayLike) -> None:
        """Split marked leaves into eight children.

        Parameters
        ----------
        marked : array_like of bool, shape (L,)
            Selection in current center order. Recompute it after every update.
        """
        selected = self._selection(marked=marked)
        if any(leaf[-1] <= 2 for leaf in selected):
            raise ValueError("Cannot exceed max_depth")
        children = set()
        for x, y, z, width in selected:
            half = width // 2
            children.update((x + i, y + j, z + k, half) for i, j, k in product((0, half), repeat=3))
        self._leaves = (self._leaves - selected) | children

    def coarsen(self, *, marked: ArrayLike) -> None:
        """Merge complete marked sibling groups by one level.

        Parameters
        ----------
        marked : array_like of bool, shape (L,)
            Selection in current center order. Partial groups remain unchanged.
        """
        groups = {}
        for x, y, z, width in self._selection(marked=marked):
            parent = 2 * width
            key = (x - x % parent, y - y % parent, z - z % parent, parent)
            groups.setdefault(key, set()).add((x, y, z, width))
        for parent, children in groups.items():
            if len(children) == 8:
                self._leaves.difference_update(children)
                self._leaves.add(parent)

    def mesh(self, *, optimize: int = 0) -> FunctionSpace:
        """Triangulate shared face tiles and join them to leaf centers.

        Parameters
        ----------
        optimize : int
            Optional native quality passes on the resulting mesh.

        Returns
        -------
        FunctionSpace
            Conforming linear tetrahedra. Large depth jumps can create
            narrow cells. Inspect cell_quality before solving.
        """
        corners = set()
        for x, y, z, width in self._leaves:
            corners.update((x + i, y + j, z + k) for i, j, k in product((0, width), repeat=3))
        nodes = {}
        cells = []
        for x, y, z, width in sorted(self._leaves):
            center = (x + width // 2, y + width // 2, z + width // 2)
            inside = nodes.setdefault(center, len(nodes))
            for axis, side in product(range(3), (0, width)):
                corner = [x, y, z]
                corner[axis] += side
                u, v = (axis + 1) % 3, (axis + 2) % 3
                stack = [(corner, width)]
                while stack:
                    base, span = stack.pop()
                    midpoint = base.copy()
                    midpoint[u] += span // 2
                    midpoint[v] += span // 2
                    if tuple(midpoint) in corners:
                        for i, j in product((0, span // 2), repeat=2):
                            child = base.copy()
                            child[u] += i
                            child[v] += j
                            stack.append((child, span // 2))
                        continue
                    face = nodes.setdefault(tuple(midpoint), len(nodes))
                    # An adjacent fine cell may split only an edge of this face.
                    for direction, offset in ((u, 0), (u, span), (v, 0), (v, span)):
                        lower = base.copy()
                        lower[v if direction == u else u] += offset
                        upper = lower.copy()
                        upper[direction] += span
                        segments = [(tuple(lower), tuple(upper))]
                        while segments:
                            first, last = segments.pop()
                            middle = tuple((a + b) // 2 for a, b in zip(first, last))
                            if middle in corners:
                                segments.extend(((first, middle), (middle, last)))
                            else:
                                cells.append((inside, face, nodes.setdefault(first, len(nodes)), nodes.setdefault(last, len(nodes))))
        points = self._origin + np.asarray(list(nodes)) * self._size / self._extent
        space = FunctionSpace(points=points, cells=cells)
        return space.optimized(passes=optimize) if optimize else space


def delaunay_mesh(*, points: ArrayLike, optimize: int = 0) -> FunctionSpace:
    """Triangulate an unconstrained convex point cloud using optional SciPy.

    Parameters
    ----------
    points : array_like, shape (N, 2) or (N, 3)
        Unique points in meters spanning the spatial dimension.
    optimize : int
        Native quality passes. Positive counts may change the triangulation.

    Returns
    -------
    FunctionSpace
        Linear simplices covering the convex hull. Holes, interface constraints
        and prescribed facets are unsupported.
    """
    from scipy.spatial import Delaunay

    coordinates = _real(values=points, name="points")
    if coordinates.ndim != 2 or coordinates.shape[1] not in (2, 3) or len(np.unique(coordinates, axis=0)) != len(coordinates):
        raise ValueError("Expected distinct points in 2D or 3D")
    space = FunctionSpace(points=coordinates, cells=Delaunay(coordinates).simplices)
    return space.optimized(passes=optimize) if optimize else space


def goal_refine(*, mesh, diffusion, reaction, source, detector, fraction=0.5) -> tuple[FunctionSpace, float, np.ndarray]:
    """Refine linear tetrahedra for a weighted integral of a screened Poisson field.

    Parameters
    ----------
    mesh : FunctionSpace
        P1 tetrahedra in metres with homogeneous Neumann exterior.
    diffusion, reaction : float or ndarray, shape (T,)
        Positive piecewise constant coefficients. For heat use W/(m K)
        and W/(m³ K) with temperature rise measured relative to ambient.
    source, detector : float or ndarray, shape (T,)
        Volume load density and quantity-of-interest weight. In the heat
        example use W/m³ and inverse detector volume (1/m³).
    fraction : float
        Fraction of absolute local dual residuals to mark in (0,1].

    Returns
    -------
    tuple
        Adapted space, coarse observable and signed contributions per
        original cell. The sum estimates the change to a uniformly bisected
        solve with inherited cell data. It is not a continuous error bound.
        The enriched adjoint requires a temporary refined grid.
    """
    refined, value, indicators, _ = _goal_step(mesh=mesh, diffusion=diffusion, reaction=reaction, source=source, detector=detector, fraction=fraction)
    return refined, value, indicators


def solve_goal(*, mesh, diffusion, reaction, source, detector, accuracy="standard", absolute=0.0, max_levels=5, max_cells=100000, fraction=0.5) -> dict[str, object]:
    """Adapt a screened Poisson problem for an integrated sensor.

    Parameters
    ----------
    mesh, diffusion, reaction, source, detector, fraction
        As for goal_refine. Cell data are inherited from parents.
    accuracy : str or float
        Preview, standard, high or research (5%, 1%, 0.1%, 0.01%),
        or a positive relative fraction below one.
    absolute : float
        Absolute allowance in observable units, used near zero.
    max_levels, max_cells : int
        Caps on solved primal levels and accepted primal tetrahedra.
        The enriched adjoint requires additional temporary memory.

    Returns
    -------
    dict
        Last solved mesh, nodal field, indicators, observable and history.
        Both the absolute indicator sum and two successive changes must
        meet the target. An exactly represented constant is accepted early.
        These are empirical checks, not bounds on continuum error.
    """
    if isinstance(accuracy, str):
        accuracy = {"preview": 0.05, "standard": 0.01, "high": 0.001, "research": 0.0001}.get(accuracy.lower())
    if type(accuracy) not in (int, float) or not 0 < accuracy < 1 or not 0 <= absolute < np.inf:
        raise ValueError("Choose a known accuracy or relative fraction and a finite absolute allowance.")
    if type(max_levels) is not int or max_levels < 1 or type(max_cells) is not int or max_cells < len(mesh.cells):
        raise ValueError("Allow at least one solve and the initial cell count.")
    count = len(mesh.cells)
    data = {name: _coefficient(values=value, name=name, count=count) for name, value in dict(diffusion=diffusion, reaction=reaction, source=source, detector=detector).items()}
    history = []
    stable = 0
    reason = "level limit"
    passed = False
    for level in range(max_levels):
        refined, value, indicators, field = _goal_step(mesh=mesh, fraction=fraction, **data)
        estimate = float(np.sum(abs(indicators)))
        target = absolute + accuracy * abs(value)
        change = abs(value - history[-1]["value"]) if history else None
        stable = stable + 1 if change is not None and change <= target else 0
        history.append(dict(cells=len(mesh.cells), value=value, change=change, estimate=estimate, target=target))
        constant = np.all(data["source"] / data["reaction"] == data["source"][0] / data["reaction"][0])
        if estimate <= target and (stable >= 2 or constant):
            passed = True
            reason = "constant solution" if constant else "target met"
            break
        if len(refined.cells) <= len(mesh.cells):
            reason = "no marked cells"
            break
        if len(refined.cells) > max_cells:
            reason = "cell limit"
            break
        if level + 1 < max_levels:
            data = {name: values[refined.parent_cells] for name, values in data.items()}
            mesh = refined
    return dict(mesh=mesh, field=field, indicators=indicators, value=value, passed=passed, reason=reason, history=history)


def _goal_step(*, mesh, diffusion, reaction, source, detector, fraction):
    """Solve primal and dual problems on nested meshes and propose a refinement."""
    if mesh.order != 1 or mesh.points.shape[1] != 3 or not 0 < fraction <= 1:
        raise ValueError("Use linear tetrahedra and a marking fraction in (0,1].")
    count = len(mesh.cells)
    k, r, q, g = (_coefficient(values=value, name=name, count=count) for name, value in (("diffusion", diffusion), ("reaction", reaction), ("source", source), ("detector", detector)))
    if np.min(k) <= 0 or np.min(r) <= 0:
        raise ValueError("Use positive coefficients for a coercive scalar problem.")
    load = mesh.integral_weights(coefficient=q)
    goal = mesh.integral_weights(coefficient=g)
    factors = mesh.assembly_plan().assemble(diffusion=k, reaction=r).factorize()
    primal = factors.solve(rhs=load)
    dual = factors.solve(rhs=goal)
    fine = mesh.refine(marked=np.arange(count))
    parents = fine.parent_cells
    enriched = fine.matrix_free(diffusion=k[parents], reaction=r[parents]).solve(rhs=fine.integral_weights(coefficient=g[parents]), rtol=1e-11)
    indicators = np.zeros(count)
    # Interpolate through each parent directly instead of spatial searches.
    for start in range(0, len(parents), 16384):
        part = slice(start, start + 16384)
        index = parents[part]
        vertices = mesh.cells[index]
        points = mesh.points[vertices]
        child = fine.cells[part]
        xyz = fine.points[child]
        local = (xyz - points[:, :1]) @ np.linalg.inv(points[:, 1:] - points[:, :1])
        bary = np.concatenate((1 - local.sum(axis=2, keepdims=True), local), axis=2)
        u = np.einsum("ijk,ik->ij", bary, primal[vertices])
        z = enriched[child] - np.einsum("ijk,ik->ij", bary, dual[vertices])
        gradients = np.linalg.inv(xyz[:, 1:] - xyz[:, :1]) @ np.stack((u[:, 1:] - u[:, :1], z[:, 1:] - z[:, :1]), axis=2)
        stiffness = np.sum(gradients[:, :, 0] * gradients[:, :, 1], axis=1)
        mass = (u.sum(1) * z.sum(1) + (u * z).sum(1)) / 20
        residual = fine.measures[part] * (q[index] * z.mean(1) - k[index] * stiffness - r[index] * mass)
        np.add.at(indicators, index, residual)
    snapshot = TetrahedralMesh(points=mesh.points, cells=mesh.cells, labels=mesh.cell_labels, names=mesh.region_names)
    marked = snapshot.mark(residual=indicators, adjoint=np.ones(count), fraction=fraction)
    return mesh.refine(marked=marked) if len(marked) else mesh, float(goal @ primal), indicators, primal


def flux_metric(*, points, cells, flux, marked, stretch=2.0) -> np.ndarray:
    """Orient local bisections along the strongest flux jump across a facet.

    Parameters
    ----------
    points, cells : array_like
        Coordinates (N,3) in metres and tetrahedron indices (M,4).
    flux : array_like, shape (M,3)
        Real element heat flux, current density or electric displacement in SI.
    marked : integer array_like
        Tetrahedra in requested output order.
    stretch : float
        Ratio of tangential to normal target lengths, from one to four.

    Returns
    -------
    ndarray
        Relative symmetric metric per marked cell (K,3,3). Multiply by
        inverse squared base spacing for absolute sizing. Zero jumps use
        identity. This is a refinement heuristic, not an error bound.
    """
    xyz = _real(values=points, name="points")
    vectors = _real(values=flux, name="flux")
    indices, selected = np.asarray(cells), np.asarray(marked)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or indices.ndim != 2 or indices.shape[1] != 4 or not len(indices) or indices.dtype.kind not in "iu" or indices.min() < 0 or indices.max() >= len(xyz):
        raise ValueError("Provide valid tetrahedral indices and coordinates.")
    if selected.ndim != 1 or selected.dtype.kind not in "iu" or np.any(selected >= len(indices)) or np.any(selected < 0) or vectors.shape != (len(indices), 3) or not 1 <= stretch <= 4:
        raise ValueError("Check fluxes, marked cells and metric stretch.")
    # Only retain faces touching a marked cell. This keeps local studies
    # from allocating a second full adjacency graph.
    facets = np.sort(indices[selected][:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]], axis=2).reshape(-1, 3)
    if not len(selected):
        return np.empty((0, 3, 3))
    record = np.dtype([(name, indices.dtype) for name in ("a", "b", "c")])
    keys, inverse = np.unique(np.ascontiguousarray(facets).view(record).ravel(), return_inverse=True)
    lower = np.full(len(keys), len(indices), dtype=int)
    upper = np.full(len(keys), -1, dtype=int)
    for side in range(4):
        faces = np.sort(np.delete(indices, side, axis=1), axis=1)
        codes = np.ascontiguousarray(faces).view(record).ravel()
        ids = np.searchsorted(keys, codes).clip(max=len(keys) - 1)
        hits = np.flatnonzero(keys[ids] == codes)
        np.maximum.at(upper, ids[hits], hits)
        np.minimum.at(lower, ids[hits], hits)
    a, b, c = xyz[facets].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths == 0):
        raise ValueError("Degenerate marked face.")
    normals /= lengths[:, None]
    jumps = np.abs(np.einsum("ij,ij->i", vectors[upper[inverse]] - vectors[lower[inverse]], normals))
    jumps[jumps <= np.linalg.norm(vectors, axis=1).max() * 1e-10] = 0
    best = 4 * np.arange(len(selected)) + jumps.reshape(-1, 4).argmax(axis=1)
    directions = normals[best]
    directions[jumps[best] == 0] = 0
    return np.eye(3) + (stretch**2 - 1) * directions[:, :, None] * directions[:, None, :]
