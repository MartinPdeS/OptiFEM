"""Finite element spaces and reusable assembly plans."""

import numpy as np
from numpy.typing import ArrayLike
from . import _native
from .core.arrays import _numeric, _magnitude, _real, _workers, _coefficient
from .core.operators import SparseLU, SparseMatrix, ElementOperator, LinearSolver

__all__ = ["FunctionSpace", "AssemblyPlan", "SparseLU", "SparseMatrix", "ElementOperator", "LinearSolver"]


class FunctionSpace:
    """Continuous scalar Lagrange basis on a conforming mesh.

    Parameters
    ----------
    points : array_like, shape (N, d)
        Coordinates in meters, with d equal to 2 or 3.
    cells : integer array_like, shape (T, d + 1), (T, 6) or (T, 10)
        Zero-based triangle or tetrahedron connectivity, either orientation.
        For quadratic triangles, supply three vertices followed by shared
        edge nodes in local order 01, 12, 20. Curved triangle edges are supported.
        Quadratic tetrahedra use four vertices followed by shared straight
        edge midpoints in order 01, 12, 20, 03, 13, 23.
    workers : int
        Native threads for element geometry.

    Notes
    -----
    Mesh buffers are copied into owned, read-only C-contiguous float64 and
    int64 arrays. Supply a nonoverlapping mesh with matching shared faces.
    """

    def __init__(self, *, points: ArrayLike, cells: ArrayLike, workers: int = 1) -> None:
        if np.asarray(cells).dtype.kind not in "iu":
            raise TypeError("cells must contain integer indices")
        coordinates = _real(values=_magnitude(points, "m"), name="points")
        if coordinates.ndim != 2 or np.ndim(cells) != 2:
            raise ValueError("Points and cells must be matrices")
        self._space = _native.Space(coordinates, np.asarray(cells, dtype=np.int64), _workers(workers=workers))

    @classmethod
    def _from_native(cls, *, space: _native.Space) -> "FunctionSpace":
        """Wrap an already assembled space without copying or recomputing it."""
        result = cls.__new__(cls)
        result._space = space
        return result

    @property
    def points(self) -> np.ndarray:
        """Read-only nodal coordinates in meters, shape (N, d)."""
        return self._space.points

    @property
    def cells(self) -> np.ndarray:
        """Read-only nodal connectivity, one row per element."""
        return self._space.cells

    @property
    def cell_labels(self) -> np.ndarray:
        """Read-only integer indices into region_names, one per cell."""
        return self._space.cell_labels

    @property
    def region_names(self) -> tuple[str, ...]:
        """Region names in insertion order, starting with background."""
        return tuple(self._space.region_names)

    def face_indices(self, *, name: str) -> np.ndarray:
        """Select exterior facets on an axis-aligned bounding plane.

        Parameters
        ----------
        name : str
            Axis and bound, for example x_max or z_min.

        Returns
        -------
        numpy.ndarray
            One-dimensional integer indices into boundary_facets.
        """
        return self._space.face_indices(name)

    @property
    def order(self) -> int:
        """Polynomial order of the scalar basis."""
        return self._space.order

    @property
    def measures(self) -> np.ndarray:
        """Cell areas in m² or volumes in m³, shape (T,)."""
        return self._space.measures

    @property
    def boundary_facets(self) -> np.ndarray:
        """Exterior nodes per facet. Quadratic faces use vertices then edges 01, 12, 20."""
        return self._space.boundary_facets

    @property
    def boundary_measures(self) -> np.ndarray:
        """Exterior lengths in m or areas in m², shape (F,)."""
        return self._space.boundary_measures

    def quadratic(self, *, circular_radii: ArrayLike = ()) -> "FunctionSpace":
        """Enrich linear triangles or tetrahedra with one shared node per edge.

        Parameters
        ----------
        circular_radii : array_like
            Origin-centered interface radii in meters. Edges with both
            endpoints on one listed circle are fitted to that circle.
            Use only for triangles conforming to those interfaces.

        Returns
        -------
        FunctionSpace
            Six-node triangles or ten-node tetrahedra. Original nodes come
            first. Cell order and material labels are preserved.
        """
        if self.order != 1:
            raise ValueError("Enrichment requires linear elements")
        radii = _real(values=circular_radii, name="circular_radii")
        if radii.ndim != 1 or np.any(radii <= 0):
            raise ValueError("circular_radii must be a positive vector")
        return self._from_native(space=self._space.quadratic(radii))

    def curved_boundary(self, *, project, workers: int = 1) -> "FunctionSpace":
        """Enrich linear tetrahedra and project exterior edge nodes once.

        Parameters
        ----------
        project : callable
            Receives midpoint coordinates (M, 3) in metres and returns new
            positions of the same shape. Leave unselected rows unchanged.
        workers : int
            Native threads for isoparametric integration.

        Returns
        -------
        FunctionSpace
            Ten-node scalar elements. Jacobians are checked at quadrature
            points only. Use a sufficiently fine starting mesh.
        """
        if self.cells.shape[1] != 4:
            raise ValueError("Expected linear tetrahedra")
        space = self.quadratic()
        indices = np.unique(space.boundary_facets[:, 3:]).astype(np.int32)
        original = space.points[indices]
        positions = _real(values=project(original.copy()), name="projected coordinates")
        if positions.shape != original.shape:
            raise ValueError("Expected one position per exterior edge")
        changed = np.any(original != positions, axis=1)
        return self._from_native(space=space._space.curved(indices[changed], positions[changed], _workers(workers=workers)))

    @property
    def element_bytes(self) -> int:
        """Return retained local mass, stiffness and facet matrix bytes."""
        return self._space.element_bytes

    def assembly_plan(self, *, workers: int = 1) -> "AssemblyPlan":
        """Cache the sparse structure for repeated assembly.

        Parameters
        ----------
        workers : int
            Native threads for construction and assembly.

        Returns
        -------
        AssemblyPlan
            Reusable plan for this fixed mesh.
        """
        return AssemblyPlan(space=self, workers=workers)

    def matrix_free(self, *, diffusion: ArrayLike = 1, reaction: ArrayLike = 0, boundary: ArrayLike = 0, workers: int = 1) -> "ElementOperator":
        """Create a real operator without assembling a global matrix.

        Parameters
        ----------
        diffusion, reaction : array_like
            Scalar or per-cell stiffness and mass coefficients (m and 1/m for diffusion).
        boundary : array_like
            Scalar or per-facet surface mass coefficient (dimensionless for diffusion).
        workers : int
            Maximum concurrent workers for wide batches.

        Returns
        -------
        ElementOperator
            Weighted sum of the three forms sharing this space.
        """
        return ElementOperator(space=self, diffusion=diffusion, reaction=reaction, boundary=boundary, workers=workers)

    def _assemble(self, *, kind: str, coefficient: ArrayLike, count: int, workers: int) -> SparseMatrix:
        """Select the native operator precision from the coefficient dtype."""
        values = _coefficient(values=coefficient, count=count, name="coefficient", allow_complex=True)
        method = getattr(self._space, ("complex_" if np.iscomplexobj(values) else "") + kind)
        return SparseMatrix(operator=method(values, _workers(workers=workers)))

    def stiffness(self, *, coefficient: ArrayLike = 1.0, workers: int = 1) -> SparseMatrix:
        """Assemble the gradient matrix.

        Parameters
        ----------
        coefficient : scalar or array_like, shape (T,)
            Real or complex weights in cells order.
        workers : int
            Maximum assembly threads, from 1 to 64.

        Returns
        -------
        SparseMatrix
            Square nodal operator in float64 or complex128.
        """
        return self._assemble(kind="stiffness", coefficient=coefficient, count=len(self.cells), workers=workers)

    def mass(self, *, coefficient: ArrayLike = 1.0, workers: int = 1) -> SparseMatrix:
        """Assemble the consistent mass matrix.

        Parameters
        ----------
        coefficient : scalar or array_like, shape (T,)
            Real or complex weights in cells order.
        workers : int
            Maximum assembly threads, from 1 to 64.

        Returns
        -------
        SparseMatrix
            Square nodal operator in float64 or complex128.
        """
        return self._assemble(kind="mass", coefficient=coefficient, count=len(self.cells), workers=workers)

    def boundary_mass(self, *, coefficient: ArrayLike = 1.0, workers: int = 1) -> SparseMatrix:
        """Assemble the boundary mass matrix.

        Parameters
        ----------
        coefficient : scalar or array_like, shape (F,)
            Real or complex weights in boundary_facets order.
        workers : int
            Maximum assembly threads, from 1 to 64.

        Returns
        -------
        SparseMatrix
            Square nodal operator in float64 or complex128.
        """
        return self._assemble(
            kind="boundary_mass",
            coefficient=coefficient,
            count=len(self.boundary_facets),
            workers=workers,
        )

    def integrate_quantity(self, *, values, boundary: bool = False):
        """Integrate a nodal Pint quantity over the domain or exterior boundary.

        Supply (N,) or (N, S) values. Returns a quantity in base units,
        including the physical measure. Convert absolute temperatures to
        kelvin or supply temperature differences before integration.
        """
        if not hasattr(values, "to_base_units") or type(boundary) is not bool:
            raise TypeError("Provide a nodal Pint quantity and boolean boundary flag")
        base = values.to_base_units()
        samples = _numeric(values=base.magnitude, name="values")
        if samples.ndim not in (1, 2) or len(samples) != len(self.points):
            raise ValueError("Provide one sample per mesh node")
        integral = self.integral_weights(boundary=boundary) @ samples
        measure = type(base)(1, "meter") ** (self.points.shape[1] - int(boundary))
        return integral * base.units * measure

    def integral_weights(self, *, coefficient: ArrayLike = 1, boundary: bool = False) -> np.ndarray:
        """Integrate each nodal basis function over the mesh or its boundary.

        Parameters
        ----------
        coefficient : array_like
            Real or complex scalar or one weight per cell (boundary facet
            when boundary is true), in connectivity order.
        boundary : bool
            Select exterior facets instead of the full domain.

        Returns
        -------
        ndarray
            Shape (N,) in coefficient units times m**d or m**(d-1).
            Multiply with @ by nodal values (N,) or (N, S) to integrate
            without complex conjugation. Also usable as a weak load.
        """
        entities = self.boundary_facets if boundary else self.cells
        weights = _coefficient(values=coefficient, count=len(entities), name="coefficient", allow_complex=True)
        if self.order == 1:
            measures = self.boundary_measures if boundary else self.measures
            result = np.zeros(len(self.points), dtype=weights.dtype)
            np.add.at(result, entities, (measures * weights / entities.shape[1])[:, None])
            return result
        # Partition of unity includes curved mid-edge basis functions.
        assemble = self.boundary_mass if boundary else self.mass
        return assemble(coefficient=weights).sum(axis=1).ravel()

    def sample_grid(self, *, values: ArrayLike, x: ArrayLike, y: ArrayLike, workers: int = 1) -> np.ndarray:
        """Evaluate a real nodal field on a Cartesian grid of a triangular mesh.

        Parameters
        ----------
        values : array_like, shape (N,)
            Field amplitudes at all nodes, including quadratic edge nodes.
        x, y : array_like
            Sorted one-dimensional coordinate arrays in meters.
        workers : int
            Native threads for independent grid tiles.

        Returns
        -------
        ndarray, shape (len(y), len(x))
            Interpolated values. Points outside the mesh and points where
            the inverse coordinate map fails to converge are NaN.
        """
        vectors = [_real(values=data, name=name) for name, data in (("values", values), ("x", x), ("y", y))]
        if any(data.ndim != 1 for data in vectors):
            raise ValueError("Field and grid axes must be vectors")
        return self._space.sample_grid(*vectors, _workers(workers=workers))

    @property
    def cell_quality(self) -> np.ndarray:
        """Mean-ratio quality per straight cell, from zero to one (regular)."""
        return self._space.quality()

    def quality_report(self, *, threshold: float = 0.1) -> dict[str, int | float]:
        """Summarize dimensionless quality of straight simplices.

        Parameters
        ----------
        threshold : float
            Count cells strictly below this value in [0, 1].

        Returns
        -------
        dict
            Cell count, minimum, first percentile, median and poor cell count.
        """
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")
        quality = self.cell_quality
        return dict(
            cells=len(quality),
            minimum=float(quality.min()),
            percentile_1=float(np.percentile(quality, 1)),
            median=float(np.median(quality)),
            poor=int(np.count_nonzero(quality < threshold)),
        )

    def refine(self, *, marked: ArrayLike) -> "FunctionSpace":
        """Bisect the longest edge of each selected linear simplex.

        Parameters
        ----------
        marked : array_like
            One-dimensional cell indices or a Boolean mask of shape (T,).

        Returns
        -------
        FunctionSpace
            Independent mesh with matching splits on shared faces. Child
            cells inherit materials. Existing faceted boundaries stay planar.
        """
        indices = np.asarray(marked)
        if indices.ndim != 1:
            raise ValueError("Expected one-dimensional cell selection")
        if indices.dtype.kind == "b":
            if len(indices) != len(self.cells):
                raise ValueError("Mask length must equal cell count")
            indices = np.flatnonzero(indices)
        if indices.size and (indices.dtype.kind not in "iu" or indices.min() < 0 or indices.max() >= len(self.cells)):
            raise ValueError("Expected valid cell indices")
        return self._from_native(space=self._space.refine(indices.astype(np.int32)))

    @property
    def parent_cells(self) -> np.ndarray:
        """Original cell index per child after refine, otherwise empty."""
        return self._space.parents

    @property
    def parent_facets(self) -> np.ndarray:
        """Original exterior facet index per child after refine, otherwise empty."""
        return self._space.face_parents

    def optimized(self, *, passes: int = 1) -> "FunctionSpace":
        """Smooth free interior nodes and try local triangle or tetrahedron flips.

        Parameters
        ----------
        passes : int
            Number of passes. Exterior and material interface nodes stay fixed.

        Returns
        -------
        FunctionSpace
            New linear mesh with region labels. Recompute any externally
            assigned coefficients because connectivity can change.
        """
        return self._from_native(space=self._space.optimized(passes))


class AssemblyPlan:
    """Fixed mesh and sparsity pattern for real diffusion operators.

    Parameters
    ----------
    space : FunctionSpace
        Mesh retained for the lifetime of the plan.
    workers : int
        Number of assembly threads.
    """

    def __init__(self, *, space: FunctionSpace, workers: int = 1):
        self._workers = _workers(workers=workers)
        self._plan = _native.AssemblyPlan(space._space, self._workers)
        self._cells = len(space.cells)
        self._facets = len(space.boundary_facets)

    @property
    def storage_bytes(self) -> int:
        """Return native plan storage in bytes, excluding shared mesh data."""
        return self._plan.storage_bytes

    def assemble(self, *, diffusion: ArrayLike = 1, reaction: ArrayLike = 0, boundary: ArrayLike = 0) -> SparseMatrix:
        """Assemble a new matrix while retaining structural zeros.

        Parameters
        ----------
        diffusion, reaction : array_like
            Real scalar or per-cell stiffness and mass weights.
        boundary : array_like
            Real scalar or per-facet boundary mass weights.

        Returns
        -------
        SparseMatrix
            Independent matrix suitable for symbolic reuse.
        """
        stiffness = _coefficient(values=diffusion, count=self._cells, name="diffusion")
        mass = _coefficient(values=reaction, count=self._cells, name="reaction")
        leakage = _coefficient(values=boundary, count=self._facets, name="boundary")
        return SparseMatrix(operator=self._plan.assemble(stiffness, mass, leakage, self._workers))
