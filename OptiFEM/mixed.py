"""Named nodal fields, weak forms and affine elimination for sparse systems."""

from collections.abc import Mapping
from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike
from .space import FunctionSpace, SparseMatrix
from .core.arrays import _block_widths, _numeric


class MixedSpace:
    """Group nodal fields on a shared triangle or tetrahedron mesh.

    Parameters
    ----------
    space : FunctionSpace
        Linear or quadratic geometry in meters.
    fields : mapping of str to int
        Names and positive component counts in global field order.
        Components occupy contiguous blocks of nodes.
    """

    def __init__(self, *, space: FunctionSpace, fields: Mapping[str, int]):
        if not fields:
            raise ValueError("Provide at least one field")
        self.space = space
        self.size = 0
        self._indices = {}
        for name, width in fields.items():
            if not isinstance(name, str) or not name.strip() or isinstance(width, bool) or not isinstance(width, (int, np.integer)) or width < 1:
                raise ValueError("Expected named fields with positive integer component counts")
            stop = self.size + int(width) * len(space.points)
            indices = np.arange(self.size, stop).reshape(int(width), -1).T
            indices.flags.writeable = False
            self._indices[name] = indices
            self.size = stop

    def dofs(self, *, field: str) -> np.ndarray:
        """Return global indices by node for a named field.

        Parameters
        ----------
        field : str
            Registered field name.

        Returns
        -------
        ndarray
            Shape (N,) for a scalar or (N, components) for a vector.
            Index a global solution with this array to recover field values.
        """
        indices = self._indices[field]
        return indices[:, 0] if indices.shape[1] == 1 else indices

    def assemble(self, *, blocks: Mapping[tuple[str, str], ArrayLike | SparseMatrix]) -> SparseMatrix:
        """Scatter a sparse collection of test and trial blocks.

        Parameters
        ----------
        blocks : mapping
            Keys are (test name, trial name). Values are integrated local
            arrays (cells, test DOFs, trial DOFs), with component before
            local node, or assembled square SparseMatrix blocks. Missing
            pairs contribute zero.

        Returns
        -------
        SparseMatrix
            Global square matrix in field order, preserving complex entries.
        """
        if not blocks:
            raise ValueError("Provide at least one block")
        rows, columns, entries = [], [], []
        for (test, trial), block in blocks.items():
            left, right = self._indices[test].T, self._indices[trial].T
            if isinstance(block, SparseMatrix):
                if block.shape != (left.size, right.size):
                    raise ValueError("Incorrect assembled block dimensions")
                data, indices, offsets = block._operator.csr()
                rows.append(np.repeat(left.ravel(), np.diff(offsets)))
                columns.append(right.ravel()[indices])
                entries.append(data)
                continue
            local = _numeric(values=block, name="block")
            count, width = self.space.cells.shape
            if local.shape != (count, len(left) * width, len(right) * width):
                raise ValueError(f"Incorrect local dimensions for {(test, trial)}")
            cell, i, j = np.nonzero(local)
            rows.append(left[i // width, self.space.cells[cell, i % width]])
            columns.append(right[j // width, self.space.cells[cell, j % width]])
            entries.append(local[cell, i, j])
        return SparseMatrix.from_coo(size=self.size, rows=np.concatenate(rows), columns=np.concatenate(columns), values=np.concatenate(entries))

    def assemble_load(self, *, blocks: Mapping[str, ArrayLike]) -> np.ndarray:
        """Scatter integrated test vectors from built-in or custom forms.

        Parameters
        ----------
        blocks : mapping
            Named arrays of shape (cells, test DOFs), component before
            local node. Each entry must already include integration weights.

        Returns
        -------
        ndarray
            Global load of shape (size,), with zero for omitted fields.
        """
        result = np.zeros(self.size)
        for field, local in blocks.items():
            indices = self._indices[field]
            data = _numeric(values=local, name=field)
            count, width = self.space.cells.shape
            if data.shape != (count, width * indices.shape[1]):
                raise ValueError(f"Incorrect local load dimensions for {field}")
            if np.iscomplexobj(data) and not np.iscomplexobj(result):
                result = result.astype(complex)
            for component, nodes in enumerate(indices.T):
                np.add.at(result, nodes[self.space.cells], data[:, component * width : (component + 1) * width])
        return result

    def load(self, *, sources: Mapping[str, ArrayLike]) -> np.ndarray:
        """Integrate cellwise sources against each field's test functions.

        Parameters
        ----------
        sources : mapping
            Scalar fields take a constant or (T,) array. Vector fields
            take (components,) or (T, components). Omitted fields get zero.

        Returns
        -------
        ndarray
            Global load of shape (size,) in source units times m**d.
        """
        result = np.zeros(self.size)
        for field, values in sources.items():
            indices = self._indices[field]
            data = _numeric(values=values, name=field)
            shape = () if indices.shape[1] == 1 else (indices.shape[1],)
            if data.shape not in (shape, (len(self.space.cells), *shape)):
                raise ValueError(f"Incorrect cell source shape for {field}")
            if np.iscomplexobj(data) and not np.iscomplexobj(result):
                result = result.astype(complex)
            for component, nodes in enumerate(indices.T):
                weights = data[..., component] if shape else data
                result[nodes] = self.space.integral_weights(coefficient=weights)
        return result


@dataclass(frozen=True)
class LinearResult:
    """Solution and diagnostics in original equation order.

    Attributes
    ----------
    values : ndarray
        Full solution, shape (N,) or (N, S), in field units.
    residual : ndarray
        Full matrix product minus load, including constraint reactions.
    relative_residual : ndarray
        Projected residual norm per source, shape (S,), divided by the
        reduced load norm. Zero loads use absolute norms.
    """

    values: np.ndarray
    residual: np.ndarray
    relative_residual: np.ndarray


class ConstrainedSystem:
    """Eliminate prescribed and tied degrees of freedom before factorization.

    Parameters
    ----------
    matrix : SparseMatrix
        Original square operator.
    dofs : integer array_like, shape (K,)
        Distinct constrained indices. An empty sequence leaves all free.
    values : array_like
        Constant or (K,) offsets in field units.
    masters : integer array_like, optional
        Free index for each tie, or -1 for prescribed values (default).
    weights : array_like
        Scalar or (K,) dimensionless multipliers. Each tied value equals
        its offset plus its multiplier times the master's value.
    method : str
        Sparse factorization or iterative method. For a real SPD system
        select "schwarz" with full-space integer partitions, overlap,
        coarse (default True), rtol and limit. Histories for the most
        recent successful load batch are stored in histories.
    **options
        Additional SparseMatrix.factorize options, including preconditioner.
        Explicit block widths refer to the full fields before constraints.
        An integer block count divides the reduced matrix equally.
    """

    def __init__(self, *, matrix: SparseMatrix, dofs: ArrayLike = (), values: ArrayLike = 0, masters: ArrayLike | None = None, weights: ArrayLike = 1, method: str = "lu", **options):
        size = matrix.shape[0]
        constrained = np.asarray(dofs)
        if constrained.ndim != 1 or (constrained.size and constrained.dtype.kind not in "iu") or np.any(constrained < 0) or np.any(constrained >= size) or len(np.unique(constrained)) != len(constrained):
            raise ValueError("Expected distinct in-range constrained indices")
        constrained = constrained.astype(np.intp)
        master = np.full(len(constrained), -1) if masters is None else np.asarray(masters)
        if master.shape != constrained.shape or (master.size and master.dtype.kind not in "iu") or np.any(master < -1) or np.any(master >= size):
            raise ValueError("Invalid master indices")
        master = master.astype(np.intp)
        free = np.ones(size, dtype=bool)
        free[constrained] = False
        tied = master >= 0
        if not np.all(free[master[tied]]):
            raise ValueError("Each master must be a free degree of freedom")
        offsets = _numeric(values=values, name="values")
        factors = _numeric(values=weights, name="weights")
        if any(data.shape not in ((), constrained.shape) for data in (offsets, factors)):
            raise ValueError("Expected scalar or per-constraint offsets and weights")
        self._matrix = matrix
        self._offset = np.zeros(size, dtype=offsets.dtype)
        self._offset[constrained] = offsets
        self._scale = np.ones(size, dtype=factors.dtype)
        self._scale[constrained] = 0
        self._scale[constrained[tied]] = np.broadcast_to(factors, constrained.shape)[tied]
        self._free = np.flatnonzero(free)
        self._active = np.flatnonzero(self._scale)
        mapping = np.full(size, -1, dtype=np.intp)
        mapping[free] = np.arange(len(self._free))
        mapping[constrained[tied]] = mapping[master[tied]]
        self._indices = mapping[self._active]
        self._shift = matrix @ self._offset
        self._solver = None
        self._stopping = None
        self.histories = ()
        blocks = options.get("blocks", 1)
        if options.get("preconditioner") in ("block_jacobi", "block_lower") and not isinstance(blocks, (int, np.integer)):
            widths = _block_widths(blocks=blocks, size=size)
            counts = np.diff(np.searchsorted(self._free, np.cumsum([0, *widths])))
            remaining = counts[counts > 0]
            if len(remaining) > 1:
                options["blocks"] = remaining
            else:
                options.pop("blocks")
                options["preconditioner"] = "none"
        if len(self._free):
            reduced = matrix
            if len(constrained):
                data, columns, offsets_csr = matrix._operator.csr()
                rows = np.repeat(np.arange(size), np.diff(offsets_csr))
                keep = (mapping[rows] >= 0) & (mapping[columns] >= 0)
                rows, columns = rows[keep], columns[keep]
                entries = self._scale[rows].conj() * data[keep] * self._scale[columns]
                reduced = SparseMatrix.from_coo(size=len(self._free), rows=mapping[rows], columns=mapping[columns], values=entries)
            if method == "schwarz":
                from .schwarz import SchwarzSolver

                labels = np.asarray(options.pop("partitions", None))
                if labels.shape != (size,) or labels.dtype.kind not in "iu" or np.any(labels < 0):
                    raise ValueError("Provide nonnegative partition labels on the full space")
                self._stopping = {k: options.pop(k) for k in ("rtol", "limit") if k in options}
                options.setdefault("coarse", True)
                self._solver = SchwarzSolver(matrix=reduced, partitions=np.unique(labels[self._free], return_inverse=True)[1], **options)
            else:
                self._solver = reduced.factorize(method=method, **options)

    def _project(self, *, columns: np.ndarray) -> np.ndarray:
        """Apply the adjoint of the free-to-full map to load columns."""
        output = np.zeros((len(self._free), columns.shape[1]), dtype=np.result_type(columns, self._scale))
        np.add.at(output, self._indices, self._scale[self._active, None].conj() * columns[self._active])
        return output

    def solve(self, *, rhs: ArrayLike) -> LinearResult:
        """Solve additional loads with the prepared factors or preconditioner.

        Parameters
        ----------
        rhs : array_like
            Full loads of shape (N,) or (N, S). Offsets apply to every column.

        Returns
        -------
        LinearResult
            Reconstructed fields and independently recomputed residuals.
        """
        loads = _numeric(values=rhs, name="rhs")
        if loads.ndim not in (1, 2) or not loads.size or loads.shape[0] != len(self._offset):
            raise ValueError("Expected a nonempty vector or column batch")
        columns = loads[:, None] if loads.ndim == 1 else loads
        reduced = self._project(columns=columns - self._shift[:, None])
        values = np.broadcast_to(self._offset[:, None], columns.shape).astype(np.result_type(reduced, self._matrix.dtype, self._offset))
        if self._solver is not None:
            if self._stopping is not None:
                solutions = [self._solver.solve(rhs=column, **self._stopping) for column in reduced.T]
                solution = np.column_stack([pair[0] for pair in solutions])
                self.histories = tuple(pair[1] for pair in solutions)
            else:
                solution = self._solver.solve(rhs=reduced)
            values[self._active] += self._scale[self._active, None] * solution[self._indices]
        residual = self._matrix @ values - columns
        norms = np.linalg.norm(reduced, axis=0)
        errors = np.linalg.norm(self._project(columns=residual), axis=0) / np.where(norms == 0, 1, norms)
        if loads.ndim == 1:
            values, residual = values[:, 0], residual[:, 0]
        return LinearResult(values=values, residual=residual, relative_residual=errors)
