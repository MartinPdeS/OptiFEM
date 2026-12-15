"""Array validation and native sparse operator interfaces."""

import numpy as np
from numpy.typing import ArrayLike
from . import _native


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

    def factorize(self) -> SparseLU:
        """Return reusable LU factors independent of this matrix.

        Returns
        -------
        SparseLU
            Owned factors for vector and multiple-column loads.
        """
        return SparseLU(operator=self._operator)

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

    Notes
    -----
    Mesh buffers are copied into owned, read-only C-contiguous float64 and
    int64 arrays. Supply a nonoverlapping mesh with matching shared faces.
    """

    def __init__(self, *, points: ArrayLike, cells: ArrayLike) -> None:
        if np.asarray(cells).dtype.kind not in "iu":
            raise TypeError("cells must contain integer indices")
        coordinates = _real(values=points, name="points")
        if coordinates.ndim != 2 or np.ndim(cells) != 2:
            raise ValueError("Points and cells must be matrices")
        self._space = _native.Space(coordinates, np.asarray(cells, dtype=np.int64))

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

    def sample_grid(self, *, values: ArrayLike, x: ArrayLike, y: ArrayLike) -> np.ndarray:
        """Evaluate a real nodal field on a Cartesian grid of a triangular mesh.

        Parameters
        ----------
        values : array_like, shape (N,)
            Field amplitudes at all nodes, including quadratic edge nodes.
        x, y : array_like
            Sorted one-dimensional coordinate arrays in meters.

        Returns
        -------
        ndarray, shape (len(y), len(x))
            Interpolated values. Points outside the mesh and points where
            the inverse coordinate map fails to converge are NaN.
        """
        vectors = [_real(values=data, name=name) for name, data in (("values", values), ("x", x), ("y", y))]
        if any(data.ndim != 1 for data in vectors):
            raise ValueError("Field and grid axes must be vectors")
        return self._space.sample_grid(*vectors)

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
