"""Overlapping subdomain solves on real positive definite systems."""

import numpy as np
from .space import SparseMatrix
from .core.arrays import _real


class SchwarzSolver:
    """Precondition conjugate gradients with additive Schwarz corrections.

    Parameters
    ----------
    matrix : SparseMatrix
        Real symmetric positive definite system after eliminating constraints.
    partitions : array_like
        Contiguous integer subdomain labels starting at zero, one per unknown.
    overlap : int
        Number of graph rings added to each partition.
    coarse : bool
        Use a balanced two-level correction with one constant per partition.
        The coarse operator and factors are replicated across ranks.
    comm : optional
        MPI-style communicator with rank, size and Allreduce. All ranks
        supply identical matrices and right-hand sides. Only subdomain
        factorizations are distributed. Every rank keeps the global system.
    """

    def __init__(self, *, matrix, partitions, overlap=1, comm=None, coarse=False):
        labels = np.asarray(partitions)
        n = matrix.shape[0]
        if matrix.dtype.kind != "f" or labels.shape != (n,) or labels.dtype.kind not in "iu" or not n or type(overlap) is not int or overlap < 0:
            raise ValueError("Check positive definite matrix, partition map and overlap")
        tags = np.unique(labels)
        if not np.array_equal(tags, np.arange(len(tags))):
            raise ValueError("Number subdomains consecutively starting at zero")
        self.matrix = matrix
        self.comm = comm
        self.blocks = []
        values, columns, offsets = map(np.asarray, matrix._operator.csr())
        self.coarse = None
        if type(coarse) is not bool:
            raise ValueError("Choose a boolean coarse correction")
        if coarse:
            # Z maps aggregate constants to fine unknowns. Assemble Z.T A Z
            # from sparse entries without materializing either dense basis.
            self.labels = labels.astype(np.intp, copy=True)
            coarse_matrix = SparseMatrix.from_coo(size=len(tags), rows=np.repeat(self.labels, np.diff(offsets)), columns=self.labels[columns], values=values)
            self.coarse = coarse_matrix.factorize(method="ldlt", positive_definite=True)
        local = np.full(n, -1, dtype=np.int64)
        ordering = np.argsort(labels)
        boundaries = np.searchsorted(labels[ordering], tags)
        for tag, group in enumerate(np.split(ordering, boundaries[1:])):
            if comm is not None and tag % comm.size != comm.rank:
                continue
            for depth in range(overlap + 1):
                lengths = offsets[group + 1] - offsets[group]
                positions = np.arange(lengths.sum()) + np.repeat(offsets[group] - np.cumsum(lengths) + lengths, lengths)
                if depth < overlap:
                    group = np.union1d(group, columns[positions])
            local[group] = np.arange(len(group))
            col = local[columns[positions]]
            active = col >= 0
            rows = np.repeat(np.arange(len(group)), lengths)
            block = SparseMatrix.from_coo(size=len(group), rows=rows[active], columns=col[active], values=values[positions[active]])
            self.blocks.append((group, block.factorize(method="ldlt", positive_definite=True)))
            local[group] = -1

    def _lift(self, residual):
        return self.coarse.solve(rhs=np.bincount(self.labels, weights=residual))[self.labels]

    def solve(self, *, rhs, rtol=1e-9, limit=500, initial=None):
        """Return the solution and measured relative residual history.

        Parameters
        ----------
        rhs, initial : array_like
            Load and optional warm start of length N.
        rtol : float
            Relative Euclidean residual threshold.
        limit : int
            Maximum number of iterations.

        Returns
        -------
        tuple
            Real nodal values and residual norms relative to the load.
        """
        load = _real(values=rhs, name="rhs")
        x = np.zeros_like(load) if initial is None else _real(values=initial, name="initial").copy()
        if x.shape != load.shape or load.shape != (self.matrix.shape[0],) or not 0 < rtol < 1 or type(limit) is not int or limit < 1:
            raise ValueError("Check load, initial guess and stopping criteria")
        norm = np.linalg.norm(load)
        if not norm:
            return np.zeros_like(load), (0.0,)
        history = []
        direction = np.zeros_like(load)
        previous = 1.0
        for step in range(limit + 1):
            residual = load - self.matrix @ x
            history.append(float(np.linalg.norm(residual) / norm))
            if history[-1] <= rtol:
                return x, tuple(history)
            if step == limit:
                break
            # Q + (I-QA) M (I-AQ), with Q=Z (Z.T A Z)^-1 Z.T.
            # Only the local part M participates in the reduction.
            local_rhs = residual
            if self.coarse is not None:
                low = self._lift(residual)
                local_rhs = residual - self.matrix @ low
            correction = np.zeros_like(load)
            for group, factor in self.blocks:
                correction[group] += factor.solve(rhs=local_rhs[group])
            if self.comm is not None:
                total = np.empty_like(load)
                self.comm.Allreduce(correction, total)
                correction = total
            if self.coarse is not None:
                correction += low - self._lift(self.matrix @ correction)
            inner = residual @ correction
            direction = correction + inner / previous * direction
            previous = inner
            curvature = direction @ (self.matrix @ direction)
            if not (inner > 0 and curvature > 0):
                raise ValueError("Schwarz CG requires a positive definite operator")
            x += inner / curvature * direction
        raise RuntimeError(f"Schwarz CG reached {limit} iterations at relative residual {history[-1]:g}")
