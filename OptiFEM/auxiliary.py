"""Auxiliary-space preconditioning for first-order Whitney edge systems."""

import numpy as np
from ._native import ConvergenceError


def auxiliary_gmres(*, points, cells, dofs, local, rhs, rtol, restart, max_iterations):
    """Solve the original complex system with multiplicative nodal corrections.

    Parameters
    ----------
    points, cells : ndarray
        Vertex positions (N, 3) in m and tetrahedra (T, 4).
    dofs, local, rhs : ndarray
        Free edge numbering (T, 6), element operators (T, 6, 6) and load (E,).
        Edges point from the lower to the higher global vertex index.
    rtol, restart, max_iterations : float, int, int
        True relative residual target, restart size and total iteration budget.

    Returns
    -------
    tuple
        Free coefficients, true residual history, iterations and method.
    """
    try:
        from scipy.sparse import coo_matrix, csr_matrix
        from scipy.sparse.linalg import LinearOperator, gmres, spilu
    except ImportError as error:
        raise ImportError("Install OptiFEM[scipy] to use auxiliary GMRES.") from error

    count = len(rhs)
    pairs = np.stack(np.triu_indices(4, 1), axis=1)
    endpoints = np.empty((count, 2), dtype=np.int64)
    interior = np.ones(len(points), bool)
    matrix = csr_matrix((count, count), dtype=complex)
    # Bound temporary triplet storage independently of the global mesh.
    for start in range(0, len(cells), 32768):
        block = slice(start, start + 32768)
        ids = dofs[block]
        vertices = cells[block][:, pairs]
        free = ids >= 0
        endpoints[ids[free]] = np.sort(vertices[free], axis=1)
        interior[vertices[~free]] = False
        rows, cols = np.broadcast_arrays(ids[:, :, None], ids[:, None, :])
        keep = (rows >= 0) & (cols >= 0)
        matrix += coo_matrix((local[block][keep], (rows[keep], cols[keep])), shape=matrix.shape).tocsr()

    diagonal = matrix.diagonal()
    smoother = 0.45 / np.maximum(abs(diagonal), np.asarray(abs(matrix).sum(axis=1)).ravel() * 0.1)
    rows = np.repeat(np.arange(count), 2)
    cols = endpoints.ravel()
    delta = points[endpoints[:, 1]] - points[endpoints[:, 0]]
    corrections = []
    # G maps scalar nodal differences to edges. Each Pi integrates one
    # Cartesian component of a linear nodal field along an oriented edge.
    for axis in range(-1, 3):
        weights = np.tile([-1.0, 1.0], count) if axis == -1 else np.repeat(delta[:, axis] * 0.5, 2)
        transfer = csr_matrix((weights, (rows, cols)), shape=(count, len(points)))[:, interior]
        transfer.eliminate_zeros()
        transfer = transfer[:, transfer.getnnz(axis=0) > 0]
        if not transfer.shape[1]:
            continue
        coarse = (transfer.T @ (matrix @ transfer)).tocsc()
        # Shift only the approximate inverse, keeping the physical operator intact.
        coarse.setdiag(coarse.diagonal() - 0.015j * np.asarray(abs(coarse).sum(axis=1)).ravel())
        factor = spilu(coarse, drop_tol=1e-3, fill_factor=6)
        corrections.append((transfer, factor))

    def apply(residual):
        """Smooth high frequencies and correct the gradient and nodal spaces."""
        update = smoother * residual
        for transfer, factor in corrections:
            update += transfer @ factor.solve(transfer.T @ (residual - matrix @ update))
        return update + smoother * (residual - matrix @ update)

    inverse = LinearOperator(matrix.shape, matvec=apply, dtype=complex)
    preconditioned = LinearOperator(matrix.shape, matvec=lambda x: matrix @ inverse.matvec(x), dtype=complex)
    history = [1.0]
    solution = np.zeros_like(rhs)
    norm = np.linalg.norm(rhs)
    steps = 0
    while steps < max_iterations:
        cycle = []
        correction, status = gmres(preconditioned, rhs - matrix @ solution, rtol=0, atol=rtol * norm, restart=min(restart, max_iterations - steps), maxiter=1, callback=cycle.append, callback_type="pr_norm")
        solution += inverse.matvec(correction)
        steps += len(cycle)
        history.append(float(np.linalg.norm(rhs - matrix @ solution) / norm))
        if history[-1] <= rtol:
            return solution, history, steps, "auxiliary"
        if status < 0 or not cycle or not np.isfinite(history[-1]):
            break
    raise ConvergenceError(f"Auxiliary GMRES missed tolerance after {steps} iterations (relative residual {history[-1]:.3g}).")
