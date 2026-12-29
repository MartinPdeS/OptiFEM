"""Experimental row-distributed complex GMRES for replicated Maxwell meshes."""

import numpy as np
from ._native import ConvergenceError


def solve_partitioned(*, local, dofs, rhs, rtol, restart, max_iterations, comm, device=False):
    """Assemble local rows, distribute Krylov vectors and check the global residual.

    All ranks must call this with identical element data, numbering, load
    and iteration settings. The input element tensors and one communication
    vector are replicated. The sparse matrix and Krylov basis are partitioned.
    """
    from scipy.sparse import coo_matrix, csr_matrix

    size, rank = comm.Get_size(), comm.Get_rank()
    n = len(rhs)
    if n < size:
        raise ValueError("Use no more ranks than free unknowns")
    cuts = np.arange(size + 1, dtype=np.int64) * n // size
    start, stop = cuts[rank : rank + 2]
    width = stop - start
    matrix = csr_matrix((width, n), dtype=complex)
    for first in range(0, len(dofs), 8192):
        chunk = slice(first, first + 8192)
        ids = dofs[chunk]
        rows, cols = np.broadcast_arrays(ids[:, :, None], ids[:, None, :])
        chosen = (rows >= start) & (rows < stop) & (cols >= 0) & (cols < n)
        matrix += coo_matrix((local[chunk][chosen], (rows[chosen] - start, cols[chosen])), shape=matrix.shape).tocsr()
    diagonal = matrix[:, start:stop].diagonal()
    inverse = np.ones_like(diagonal)
    np.divide(1, diagonal, out=inverse, where=diagonal != 0)
    if device:
        import cupy
        import cupyx.scipy.sparse

        # The launcher must restrict visibility to one assigned GPU per rank.
        if comm.allreduce(int(cupy.cuda.runtime.getDeviceCount() != 1)):
            raise ValueError("Assign exactly one visible CUDA device per MPI rank")
        matrix = cupyx.scipy.sparse.csr_matrix(matrix)

    def gather(v):
        full = np.empty(n, dtype=np.complex128)
        comm.Allgatherv(np.ascontiguousarray(v), [full, (np.diff(cuts), cuts[:-1])])
        return full

    def product(v):
        full = gather(v)
        if device:
            return (matrix @ cupy.asarray(full)).get()
        return matrix @ full

    def norm(v):
        return np.sqrt(comm.allreduce(float(np.vdot(v, v).real)))

    b = rhs[start:stop]
    scale = norm(b)
    if not scale:
        return np.zeros(n, complex), [0.0], 0, "zero"
    x = np.zeros(width, complex)
    r = b.copy()
    history = [1.0]
    steps = 0
    while steps < max_iterations:
        m = min(restart, max_iterations - steps, n)
        basis = np.zeros((m + 1, width), complex)
        h = np.zeros((m + 1, m), complex)
        target = np.zeros(m + 1, complex)
        target[0] = norm(r)
        basis[0] = r / target[0]
        for j in range(m):
            # Right preconditioning keeps the stopping test in original units.
            w = product(inverse * basis[j])
            q = basis[: j + 1]
            for _ in range(2):
                projections = np.empty(j + 1, complex)
                comm.Allreduce(q.conj() @ w, projections)
                h[: j + 1, j] += projections
                w -= projections @ q
            length = norm(w)
            h[j + 1, j] = length
            steps += 1
            if length:
                basis[j + 1] = w / length
            # One rank decides when to restart so all ranks execute the same collectives.
            decision = None
            if rank == 0:
                small = h[: j + 2, : j + 1]
                estimate = np.linalg.lstsq(small, target[: j + 2], rcond=None)[0]
                decision = bool(length == 0 or j + 1 == m or np.linalg.norm(small @ estimate - target[: j + 2]) <= rtol * scale)
            if comm.bcast(decision, root=0):
                coeff = comm.bcast(estimate if rank == 0 else None, root=0)
                x += inverse * (coeff @ q)
                break
        r = b - product(x)
        history.append(float(norm(r) / scale))
        if history[-1] <= rtol:
            return gather(x), history, steps, "mpi_cuda" if device else "mpi"
    raise ConvergenceError(f"MPI GMRES failed after {steps} iterations, residual {history[-1]:.3g}")
