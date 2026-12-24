"""Array validation and native sparse operator interfaces."""

from collections.abc import Sequence
from threading import RLock
import numpy as np
from numpy.typing import ArrayLike
from . import _native
from .backends import BatchedCG, select_backend


def _numeric(*, values: ArrayLike, name: str, allow_complex: bool = True) -> np.ndarray:
    """Convert finite SI magnitudes without discarding imaginary components."""
    if hasattr(values, "units"):
        raise TypeError(f"{name} requires numeric magnitudes without units")
    data = np.asarray(values)
    if data.dtype.kind not in ("iufc" if allow_complex else "iuf"):
        raise TypeError(f"{name} must contain {'numeric' if allow_complex else 'real numeric'} magnitudes")
    result = data.astype(np.complex128 if np.iscomplexobj(data) else np.float64, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def _real(*, values: ArrayLike, name: str) -> np.ndarray:
    """Require real values for geometry and real-valued solver inputs."""
    return _numeric(values=values, name=name, allow_complex=False)


def _block_widths(*, blocks: Sequence[int], size: int) -> list[int]:
    """Validate contiguous field sizes before extracting diagonal submatrices."""
    widths = np.asarray(blocks)
    if widths.ndim != 1 or widths.dtype.kind not in "iu" or len(widths) < 2 or np.any(widths <= 0) or sum(map(int, widths)) != size:
        raise ValueError("Provide at least two positive integer block widths summing to the matrix size")
    return widths.tolist()


def _workers(*, workers: int) -> int:
    """Validate the requested maximum number of assembly threads."""
    if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)) or not 1 <= workers <= 64:
        raise ValueError("workers must be an integer from 1 to 64")
    return int(workers)


def _coefficient(*, values: ArrayLike, count: int, name: str, allow_complex: bool = False) -> np.ndarray:
    """Broadcast a scalar or validate one value per integration cell."""
    result = _numeric(values=values, name=name, allow_complex=allow_complex)
    if result.ndim and result.shape != (count,):
        raise ValueError(f"{name} must be scalar or have shape ({count},)")
    return np.broadcast_to(result, (count,))


class SparseLU:
    """Owned sparse LU factors returned by SparseMatrix.factorize."""

    def __init__(self, *, operator: _native.Operator | _native.ComplexOperator) -> None:
        self._factors = operator.factorize()
        self._real = isinstance(operator, _native.Operator)
        self._size = operator.size

    def solve(self, *, rhs: ArrayLike) -> np.ndarray:
        """Solve additional systems without factoring again.

        Parameters
        ----------
        rhs : array_like, shape (N,) or (N, S)
            Finite real or complex nodal loads with one column per source.

        Returns
        -------
        numpy.ndarray
            Solution with the same shape as the loads.
        """
        values = _numeric(values=rhs, name="rhs")
        if values.ndim not in (1, 2) or values.shape[0] != self._size or not values.size:
            raise ValueError("Expected a nonempty right-hand side of shape (N,) or (N, S)")
        columns = values[:, None] if values.ndim == 1 else values
        if self._real and np.iscomplexobj(columns):
            result = self._factors.solve(columns.real) + 1j * self._factors.solve(columns.imag)
        else:
            result = self._factors.solve(columns)
        return result[:, 0] if values.ndim == 1 else result


class SparseMatrix:
    """An owned Eigen sparse operator, with explicit dense and CSR exports."""

    __array_priority__ = 10000

    def __init__(self, *, operator: _native.Operator | _native.ComplexOperator) -> None:
        self._operator = operator

    @classmethod
    def from_coo(cls, *, size: int, rows: ArrayLike, columns: ArrayLike, values: ArrayLike) -> "SparseMatrix":
        """Assemble a square matrix by summing duplicate entries.

        Parameters
        ----------
        size : int
            Number of degrees of freedom.
        rows, columns : integer array_like, shape (K,)
            Zero-based indices of contributions.
        values : array_like, shape (K,)
            Real or complex contributions in matching order.

        Returns
        -------
        SparseMatrix
            Assembled operator of shape (size, size).
        """
        if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or not 0 < size < np.iinfo(np.int32).max:
            raise ValueError("Expected a positive size within the sparse index range")
        data = _numeric(values=values, name="values")
        indices = [np.asarray(rows), np.asarray(columns)]
        if data.ndim != 1 or any(index.shape != data.shape or (index.size and index.dtype.kind not in "iu") for index in indices):
            raise ValueError("Expected matching vectors with integer indices")
        storage = _native.ComplexOperator if np.iscomplexobj(data) else _native.Operator
        return cls(operator=storage.from_coo(size, *indices, data))

    @classmethod
    def from_blocks(cls, *, blocks: list[list["SparseMatrix"]]) -> "SparseMatrix":
        """Join a square grid of equally sized sparse blocks.

        Parameters
        ----------
        blocks : list of lists of SparseMatrix
            Blocks ordered by block row then block column.

        Returns
        -------
        SparseMatrix
            Coupled operator with contiguous degrees of freedom per field.
        """
        if not blocks or any(len(row) != len(blocks) for row in blocks):
            raise ValueError("Expected a nonempty square grid")
        promote = any(block.dtype.kind == "c" for row in blocks for block in row)
        storage = _native.ComplexOperator if promote else _native.Operator
        operators = [[block._promote(complex_required=promote) for block in row] for row in blocks]
        return cls(operator=storage.blocks(operators))

    @property
    def storage_bytes(self) -> int:
        """Return compressed data and 32-bit index bytes, excluding allocation overhead."""
        return self.nnz * (self.dtype.itemsize + 4) + (self.shape[0] + 1) * 4

    def factorize(
        self, *, method: str = "lu", preconditioner: str = "auto", positive_definite: bool = False, rtol: float = 1e-10, max_iterations: int | None = None, restart: int = 30, blocks: int | Sequence[int] = 1, backend: str = "cpu", precision: str = "float64", workers: int = 1
    ) -> "SparseLU | LinearSolver":
        """Prepare a sparse solver for repeated right-hand sides.

        Parameters
        ----------
        method : {"lu", "auto", "ldlt", "cg", "gmres", "bicgstab"}
            LU handles arbitrary systems. CG and LDLT require real symmetric
            positive definite matrices. Auto uses CG only when declared SPD.
        preconditioner : str
            CG accepts none, jacobi, incomplete_cholesky or amg. GMRES and
            BiCGSTAB accept none, jacobi, block_jacobi or block_lower.
        positive_definite : bool
            Assert the real SPD contract for automatic selection.
        rtol : float
            Relative Euclidean residual tolerance for iterative methods.
        max_iterations : int, optional
            Iteration limit per source.
        restart : int
            Maximum Krylov dimension per GMRES restart.
        backend, precision : str
            cpu, auto, metal or cuda and float64, mixed or float32 for assembled CG.
        workers : int
            Maximum native CPU threads for independent CG columns.
        blocks : int or sequence of int
            Equal block count or explicit contiguous field widths for block Jacobi.

        Returns
        -------
        SparseLU or LinearSolver
            Prepared solver. The default preserves the original LU API.
        """
        if method == "auto":
            method = "cg" if positive_definite and self.dtype.kind == "f" else "lu"
        if method == "lu":
            select_backend(backend=backend, precision=precision, size=self.shape[0], compatible=False)
            _workers(workers=workers)
            if preconditioner not in ("auto", "none"):
                raise ValueError("LU does not use a preconditioner")
            return SparseLU(operator=self._operator)
        return LinearSolver(matrix=self, method=method, preconditioner=preconditioner, rtol=rtol, max_iterations=max_iterations, restart=restart, blocks=blocks, backend=backend, precision=precision, workers=workers)

    @property
    def dtype(self) -> np.dtype:
        """Storage type, either float64 or complex128."""
        return np.dtype(np.complex128 if isinstance(self._operator, _native.ComplexOperator) else np.float64)

    def _promote(self, *, complex_required: bool):
        """Promote real storage only for mixed operations."""
        if complex_required and self.dtype.kind != "c":
            return self._operator.as_complex()
        return self._operator

    @property
    def shape(self) -> tuple[int, int]:
        """Dimensions of the square operator."""
        return (self._operator.size, self._operator.size)

    @property
    def nnz(self) -> int:
        """Number of stored coefficients, including explicit zeros."""
        return self._operator.nnz

    def toarray(self) -> np.ndarray:
        """Return a dense copy in the stored dtype. Storage grows quadratically."""
        return self._operator.dense()

    def to_scipy(self):
        """Export a CSR copy. Requires the optional scipy extra."""
        from scipy.sparse import csr_matrix

        return csr_matrix(self._operator.csr(), shape=self.shape)

    def sum(self, axis: int | None = None):
        """Return the scalar sum or a row/column of sums for axis 0 or 1."""
        if axis is None:
            return self._operator.sum()
        if axis not in (0, 1, -1, -2):
            raise ValueError("axis must be 0 or 1")
        return np.expand_dims(self._operator.sums(axis % 2), axis % 2)

    def __getitem__(self, key):
        i, j = key
        return self._operator.get(i, j)

    def _combine(self, *, other, sign: float):
        """Sum two sparse operators after promoting to a common dtype."""
        if not isinstance(other, SparseMatrix):
            return NotImplemented
        promote = self.dtype.kind == "c" or other.dtype.kind == "c"
        left = self._promote(complex_required=promote)
        right = other._promote(complex_required=promote)
        return SparseMatrix(operator=left.combine(right, sign))

    def __add__(self, other):
        return self._combine(other=other, sign=1.0)

    def __sub__(self, other):
        return self._combine(other=other, sign=-1.0)

    def __mul__(self, value):
        if not np.isscalar(value):
            return NotImplemented
        scalar = _numeric(values=value, name="scale")
        operator = self._promote(complex_required=np.iscomplexobj(scalar))
        return SparseMatrix(operator=operator.scale(scalar.item()))

    __rmul__ = __mul__

    def _multiply(self, *, operand: ArrayLike, left: bool) -> np.ndarray:
        """Preserve the rank of a dense vector or matrix product."""
        values = _numeric(values=operand, name="operand")
        operator = self._promote(complex_required=np.iscomplexobj(values))
        if values.ndim == 1:
            dense = values[None, :] if left else values[:, None]
            return operator.apply(dense, left).ravel()
        if values.ndim != 2:
            raise ValueError("Expected a dense vector or matrix")
        return operator.apply(values, left)

    def solve(self, *, rhs: ArrayLike) -> np.ndarray:
        """Solve a real or complex linear system with sparse LU.

        Parameters
        ----------
        rhs : array_like, shape (N,) or (N, S)
            Assembled nodal loads, one column per source. Assemble any
            volume or boundary densities before calling this method.

        Returns
        -------
        numpy.ndarray
            Nodal solution with the shape of the input. One factorization
            serves all columns within this call. Singular systems raise
            RuntimeError.
        """
        values = _numeric(values=rhs, name="rhs")
        if values.ndim not in (1, 2) or values.shape[0] != self.shape[0] or not values.size:
            raise ValueError("Expected a nonempty right-hand side of shape (N,) or (N, S)")
        operator = self._promote(complex_required=np.iscomplexobj(values))
        solution = operator.solve(values[:, None] if values.ndim == 1 else values)
        return solution[:, 0] if values.ndim == 1 else solution

    def __matmul__(self, other):
        return self._multiply(operand=other, left=False)

    def __rmatmul__(self, other):
        return self._multiply(operand=other, left=True)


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
        coordinates = _real(values=points, name="points")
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
        return self._assemble(kind="boundary_mass", coefficient=coefficient, count=len(self.boundary_facets), workers=workers)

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
        """Smooth free interior nodes and try local tetrahedral flips.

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


class ElementOperator:
    """Matrix-free scalar forms created by FunctionSpace.matrix_free."""

    def __init__(self, *, space: FunctionSpace, diffusion: ArrayLike, reaction: ArrayLike, boundary: ArrayLike, workers: int):
        self._space = space
        self._fixed = None
        self.shape = (len(space.points),) * 2
        self.dtype = np.dtype(float)
        self._workers = _workers(workers=workers)
        self._coefficients = tuple(_coefficient(values=value, count=count, name=name).copy() for value, count, name in ((diffusion, len(space.cells), "diffusion"), (reaction, len(space.cells), "reaction"), (boundary, len(space.boundary_facets), "boundary")))

    def __matmul__(self, other: ArrayLike) -> np.ndarray:
        data = _real(values=other, name="field")
        if data.ndim not in (1, 2):
            raise ValueError("Expected a vector or column batch")
        if data.shape[0] != self.shape[0]:
            raise ValueError("Expected one row per node")
        inputs = data[:, None] if data.ndim == 1 else data
        if self._fixed is not None:
            inputs = inputs.copy()
            inputs[self._fixed] = 0
        result = self._space._space.apply(inputs, *self._coefficients, self._workers)
        if self._fixed is not None:
            result[self._fixed] = data.reshape(len(data), -1)[self._fixed]
        return result[:, 0] if data.ndim == 1 else result

    def diagonal(self) -> np.ndarray:
        """Return the scalar form diagonal in node order without CSR assembly."""
        values = self._space._space.element_diagonal(*self._coefficients)
        if self._fixed is not None:
            values[self._fixed] = 1
        return values

    def solve(self, *, rhs: ArrayLike, initial: ArrayLike | None = None, rtol: float = 1e-10, max_iterations: int | None = None, preconditioner: str = "jacobi") -> np.ndarray:
        """Solve an SPD system using matrix-free CG.

        Parameters
        ----------
        rhs, initial : array_like
            Nodal loads and optional initial fields of shape (N,) or (N, S).
        rtol : float
            Relative residual tolerance.
        max_iterations : int, optional
            Iteration limit per source.
        preconditioner : str
            Symmetric diagonal scaling ("jacobi") or "none".

        Returns
        -------
        ndarray
            Fields matching the input shape.
        """
        return LinearSolver(matrix=self, method="cg", preconditioner=preconditioner, rtol=rtol, max_iterations=max_iterations).solve(rhs=rhs, initial=initial)


class LinearSolver:
    """Prepared solver returned by SparseMatrix.factorize with per-source diagnostics.

    The last successful call sets iterations and relative_residuals. Direct
    LDLT has no iteration counts. Each prepared solver serializes refactors
    and solves. Different solver instances can be used concurrently.

    Parameters
    ----------
    matrix : SparseMatrix or ElementOperator
        Assembled system or matrix-free scalar operator.
    method, preconditioner : str
        See SparseMatrix.factorize for supported combinations.
    backend : str
        Choose cpu, auto, metal or cuda. Explicit GPU use requires assembled CG.
    precision : str
        Choose float64, mixed or float32. The latter requires a suitable tolerance.
    workers : int
        Maximum threads for native CPU CG columns. Matrix-free products
        use the worker count set when creating the element operator.
    rtol : float
        Relative residual tolerance per column.
    max_iterations : int, optional
        Iteration limit per source.
    restart : int
        GMRES restart length.
    blocks : int or sequence of int
        Equal block count or explicit contiguous field widths.
    """

    def __init__(self, *, matrix: SparseMatrix | ElementOperator, method: str, preconditioner: str = "auto", rtol: float = 1e-10, max_iterations: int | None = None, restart: int = 30, blocks: int | Sequence[int] = 1, backend: str = "cpu", precision: str = "float64", workers: int = 1):
        self._lock = RLock()
        self._matrix = matrix
        self.workers = _workers(workers=workers)
        self.precision = precision
        self.backend = select_backend(backend=backend, precision=precision, size=matrix.shape[0], compatible=isinstance(matrix, SparseMatrix) and method == "cg" and preconditioner in ("auto", "none", "jacobi"))
        self._device = None
        self.method = method
        self.iterations = ()
        self.relative_residuals = ()
        self._native_solver = None
        self._inverse = None
        self._blocks = []
        if max_iterations is None:
            max_iterations = max(100, matrix.shape[0])
        explicit = not isinstance(blocks, (int, np.integer))
        if explicit and preconditioner not in ("block_jacobi", "block_lower"):
            raise ValueError("Explicit field widths require block_jacobi")
        for number in (max_iterations, restart, 1 if explicit else blocks):
            if isinstance(number, bool) or not isinstance(number, (int, np.integer)) or not 1 <= number <= np.iinfo(np.int32).max:
                raise ValueError("Iteration limits, restart and blocks must be positive integers")
        if not 0 < rtol < 1:
            raise ValueError("rtol must be between zero and one")
        self.rtol, self.limit, self.restart = rtol, max_iterations, min(restart, matrix.shape[0])
        if isinstance(matrix, ElementOperator):
            if method != "cg" or preconditioner not in ("none", "jacobi", "auto"):
                raise ValueError("Element operators require CG with Jacobi or no preconditioning")
            self._device = BatchedCG(matrix=matrix, backend=self.backend, precision=precision, preconditioner=preconditioner, matrix_free=True)
        elif method in ("cg", "ldlt"):
            if matrix.dtype.kind != "f":
                raise ValueError("CG and LDLT require real symmetric positive definite operators")
            self._native_solver = _native.SymmetricSolver(matrix._operator, "direct" if method == "ldlt" else method, preconditioner, rtol, max_iterations, self.workers)
            if self.backend != "cpu" or precision != "float64":
                self._device = BatchedCG(matrix=matrix, backend=self.backend, precision=precision, preconditioner=preconditioner)
                self._native_solver = None
        elif method in ("gmres", "bicgstab"):
            if preconditioner == "jacobi":
                diagonal = matrix._operator.diagonal()
                if np.any(diagonal == 0):
                    raise ValueError("Jacobi requires nonzero diagonal entries")
                self._inverse = 1 / diagonal
            elif preconditioner in ("block_jacobi", "block_lower"):
                if explicit:
                    widths = _block_widths(blocks=blocks, size=matrix.shape[0])
                else:
                    width, remainder = divmod(matrix.shape[0], blocks)
                    if remainder or blocks < 2:
                        raise ValueError("Specify two or more equally sized blocks")
                    widths = [width] * blocks
                values, indices, offsets = matrix._operator.csr()
                start = 0
                for width in widths:
                    part = slice(offsets[start], offsets[start + width])
                    columns = indices[part] - start
                    keep = (columns >= 0) & (columns < width)
                    rows = np.repeat(np.arange(width), np.diff(offsets[start : start + width + 1]))
                    diagonal = SparseMatrix.from_coo(size=width, rows=rows[keep], columns=columns[keep], values=values[part][keep])
                    coupling = None
                    if preconditioner == "block_lower" and start:
                        lower = columns < 0
                        coupling = (rows[lower], columns[lower] + start, values[part][lower])
                    self._blocks.append((slice(start, start + width), diagonal.factorize(), coupling))
                    start += width
            elif preconditioner not in ("auto", "none"):
                raise ValueError("Unsupported preconditioner")
        else:
            raise ValueError("Unknown solution method")

    def refactor(self, *, matrix: SparseMatrix) -> None:
        """Reuse the LDLT symbolic ordering for new matrix values.

        Parameters
        ----------
        matrix : SparseMatrix
            Real SPD matrix with identical stored indices. A failed
            numerical factorization requires a successful refactor before use.
        """
        if self.method != "ldlt" or matrix.dtype.kind != "f":
            raise ValueError("Refactoring requires real LDLT")
        with self._lock:
            self._native_solver.refactor(matrix._operator)
            self._matrix = matrix

    def _precondition(self, *, vector: np.ndarray) -> np.ndarray:
        """Apply right preconditioning without changing the residual norm."""
        if self._inverse is not None:
            return vector * self._inverse
        if self._blocks:
            output = np.empty_like(vector)
            for part, factor, coupling in self._blocks:
                load = vector[part]
                if coupling is not None:
                    rows, columns, entries = coupling
                    load = load.copy()
                    np.add.at(load, rows, -entries * output[columns])
                output[part] = factor.solve(rhs=load)
            return output
        return vector

    def solve_into(self, *, rhs: np.ndarray, output: np.ndarray, batch_size: int = 1, start: int = 0, progress=None) -> None:
        """Stream source columns into an existing array or disk-backed memory map.

        Parameters
        ----------
        rhs, output : ndarray, shape (N,S)
            Separate loads and writable solution storage. Use float64 for
            real problems or complex128 for complex loads or operators.
        batch_size : int
            Maximum simultaneous source columns. The operator stays in RAM.
        start : int
            First unfinished column after an interrupted solve.
        progress : callable, optional
            Called with the number of completed columns after each write.
            Raise an exception here to interrupt between batches. Solver
            diagnostics describe only the last batch.
        """
        if not isinstance(rhs, np.ndarray) or not isinstance(output, np.ndarray) or rhs.ndim != 2 or not rhs.size or rhs.shape[0] != self._matrix.shape[0] or output.shape != rhs.shape:
            raise ValueError("Expected matching nonempty load and output matrices")
        if type(batch_size) is not int or batch_size < 1 or type(start) is not int or not 0 <= start <= rhs.shape[1]:
            raise ValueError("Invalid batch size or starting column")
        dtype = np.complex128 if np.iscomplexobj(rhs) or self._matrix.dtype.kind == "c" else np.float64
        if not output.flags.writeable or output.dtype != dtype or np.may_share_memory(rhs, output):
            raise ValueError("Use a separate writable output with matching precision")
        for first in range(start, rhs.shape[1], batch_size):
            stop = min(first + batch_size, rhs.shape[1])
            output[:, first:stop] = self.solve(rhs=rhs[:, first:stop])
            if isinstance(output, np.memmap):
                output.flush()
            if progress is not None:
                progress(stop)

    def solve(self, *, rhs: ArrayLike, initial: ArrayLike | None = None) -> np.ndarray:
        """Solve for assembled nodal loads.

        Parameters
        ----------
        rhs : array_like, shape (N,) or (N, S)
            Finite loads in matrix row order, one source per column.
        initial : array_like, optional
            Initial fields of the same shape. Only iterative methods accept guesses.

        Returns
        -------
        ndarray
            Solution matching the load shape. Nonconvergence raises RuntimeError.
        """
        real_only = self.method in ("cg", "ldlt")
        loads = _numeric(values=rhs, name="rhs", allow_complex=not real_only)
        if loads.ndim not in (1, 2) or not loads.size or loads.shape[0] != self._matrix.shape[0]:
            raise ValueError("Expected a nonempty vector or column batch")
        guess = None
        if initial is not None:
            guess = _numeric(values=initial, name="initial", allow_complex=not real_only)
            if guess.shape != loads.shape or self.method == "ldlt":
                raise ValueError("An initial guess requires matching iterative loads")
        vector = loads.ndim == 1
        if vector:
            loads = loads[:, None]
            if guess is not None:
                guess = guess[:, None]
        with self._lock:
            if self._device is not None:
                fields, counts, errors = self._device.solve(loads=loads, guess=guess, rtol=self.rtol, limit=self.limit)
            elif self._native_solver is not None:
                fields, counts, errors = self._native_solver.solve(loads, np.empty((0, 0)) if guess is None else guess)
                if self.method == "ldlt":
                    scales = np.linalg.norm(loads, axis=0)
                    errors = np.linalg.norm(loads - self._matrix @ fields, axis=0) / np.where(scales == 0, 1, scales)
            else:
                dtype = np.result_type(loads.dtype, self._matrix.dtype, guess.dtype if guess is not None else float)
                fields = np.zeros_like(loads, dtype=dtype) if guess is None else guess.astype(dtype, copy=True)
                counts, errors = [], []
                for b, x in zip(loads.T, fields.T):
                    norm = np.linalg.norm(b)
                    if norm == 0:
                        x.fill(0)
                    target = self.rtol * norm
                    r = b - self._matrix @ x
                    step = 0
                    while np.linalg.norm(r) > target and step < self.limit:
                        if self.method == "gmres":
                            length = min(self.restart, self.limit - step)
                            basis = np.empty((len(x), length + 1), dtype=dtype)
                            directions = np.empty((len(x), length), dtype=dtype)
                            h = np.zeros((length + 1, length), dtype=dtype)
                            g = np.zeros(length + 1, dtype=dtype)
                            g[0] = np.linalg.norm(r)
                            basis[:, 0] = r / g[0]
                            for j in range(length):
                                directions[:, j] = self._precondition(vector=basis[:, j])
                                w = self._matrix @ directions[:, j]
                                q = basis[:, : j + 1]
                                for _ in range(2):
                                    projection = q.conj().T @ w
                                    h[: j + 1, j] += projection
                                    w -= q @ projection
                                h[j + 1, j] = np.linalg.norm(w)
                                active = h[: j + 2, : j + 1]
                                y = np.linalg.lstsq(active, g[: j + 2], rcond=None)[0]
                                step += 1
                                if np.linalg.norm(active @ y - g[: j + 2]) <= target or h[j + 1, j] == 0:
                                    break
                                basis[:, j + 1] = w / h[j + 1, j]
                            x += directions[:, : j + 1] @ y
                        else:
                            shadow = r.copy()
                            p = r.copy()
                            for _ in range(self.limit - step):
                                z = self._precondition(vector=p)
                                v = self._matrix @ z
                                rho = np.vdot(shadow, r)
                                denominator = np.vdot(shadow, v)
                                if rho == 0 or denominator == 0:
                                    raise RuntimeError("Krylov breakdown")
                                alpha = rho / denominator
                                x += alpha * z
                                r -= alpha * v
                                step += 1
                                if np.linalg.norm(r) <= target:
                                    break
                                z = self._precondition(vector=r)
                                t = self._matrix @ z
                                if not np.vdot(t, t):
                                    raise RuntimeError("BiCGSTAB breakdown")
                                omega = np.vdot(t, r) / np.vdot(t, t)
                                if not omega:
                                    raise RuntimeError("BiCGSTAB breakdown")
                                x += omega * z
                                r -= omega * t
                                if np.linalg.norm(r) <= target:
                                    break
                                p = r + (np.vdot(shadow, r) / rho) * (alpha / omega) * (p - omega * v)
                        r = b - self._matrix @ x
                    error = np.linalg.norm(r) / (norm or 1)
                    if not np.isfinite(error) or error > self.rtol:
                        raise RuntimeError(f"{self.method} did not converge after {step} iterations")
                    counts.append(step)
                    errors.append(float(error))
            self.iterations = tuple(int(i) for i in counts)
            self.relative_residuals = tuple(float(value) for value in errors)
            return fields[:, 0] if vector else fields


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
