"""Sparse direct and vertex-patch Krylov solves for 3D Maxwell systems."""

from itertools import combinations
import numpy as np
from . import _native
from .space import _workers


def assemble_elements(*, gradients, metric, measures, reaction, source, polarization, coordinates, weights, order, workers):
    """Integrate edge matrices and loads using independent native cell rows.

    Parameters
    ----------
    gradients, metric : ndarray
        Barycentric gradients (T, 4, 3) in 1/m and diagonal stretch (T, 3).
    measures, reaction : ndarray
        Volumes in m³ and squared material wavenumbers in 1/m², shape (T,).
    source, polarization : ndarray
        Complex forcing (T, Q) and three Cartesian electric components.
    coordinates, weights : ndarray
        Barycentric points (Q, 4) and normalized quadrature weights (Q,).
    order, workers : int
        Element order and number of native assembly threads.

    Returns
    -------
    tuple
        Local matrices (T, D, D) and forces (T, D) for D = 6 or 20.
    """
    matrix, load = _native.maxwell_elements(
        gradients.reshape(len(measures), 12),
        measures[:, None] / metric,
        (reaction * measures)[:, None] * metric,
        measures[:, None] * source,
        polarization,
        coordinates,
        weights,
        order,
        _workers(workers=workers),
    )
    return matrix.reshape(len(load), load.shape[1], load.shape[1]), load


def solve_edges(*, matrix, rhs, cells, dofs, solver, rtol, max_iterations):
    """Solve an indefinite edge system with a checked unpreconditioned residual.

    Parameters
    ----------
    matrix, rhs : sparse matrix, ndarray
        Free system (N, N) and complex load (N,).
    cells, dofs : ndarray
        Vertex IDs (T, 4) and free edge/face numbering (T, D), with -1 fixed.
    solver : str
        Direct sparse LU, iterative GMRES or automatic selection.
    rtol, max_iterations : float, int
        Relative Euclidean tolerance and Krylov iteration budget.

    Returns
    -------
    tuple
        Free coefficients, relative residual, method used and iteration count.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import gmres, spsolve

    if solver not in ("auto", "direct", "iterative") or not 0 < rtol < 1 or type(max_iterations) is not int or max_iterations < 1:
        raise ValueError("Check Maxwell solver, tolerance and iteration limit.")
    norm = np.linalg.norm(rhs)
    if not norm:
        return np.zeros_like(rhs), 0.0, "zero", 0
    method = ("iterative" if len(rhs) >= 10000 else "direct") if solver == "auto" else solver
    iterations = 0
    if method == "iterative":
        # All edges (and enriched faces) incident on one vertex form a
        # patch. This keeps local gradients together in the curl nullspace.
        matrix = matrix.tocsr()
        order = 1 if dofs.shape[1] == 6 else 2
        rows, columns = [], []
        for width, ids in [(2, dofs[:, : 6 * order]), (3, dofs[:, 6 * order :])]:
            if not ids.size:
                continue
            entities = np.repeat(cells[:, list(combinations(range(4), width))], order, axis=1)
            rows.append(entities[ids >= 0].ravel())
            columns.append(np.repeat(ids[ids >= 0], width))
        vertices = np.concatenate(rows)
        incidence = coo_matrix((np.ones(len(vertices)), (vertices, np.concatenate(columns))), shape=(int(cells.max()) + 1, len(rhs))).tocsr()
        sizes = np.diff(incidence.indptr)
        parts = []
        # Batch equal-size dense inverses. The imaginary shift regularizes
        # patch resonances only, leaving the global operator unchanged.
        for size in np.unique(sizes[sizes > 0]):
            if size > 512:
                raise ValueError("Excessive Maxwell vertex valence. Reduce local refinement.")
            starts = incidence.indptr[np.flatnonzero(sizes == size)]
            batch_size = min(256, 524288 // int(size) ** 2)
            for start in range(0, len(starts), batch_size):
                indices = incidence.indices[starts[start : start + batch_size, None] + np.arange(size)]
                row = np.repeat(indices, size, axis=1).ravel()
                col = np.tile(indices, (1, size)).ravel()
                blocks = np.asarray(matrix[row, col]).reshape(-1, size, size)
                diagonal = np.arange(size)
                blocks[:, diagonal, diagonal] -= 0.025j * abs(blocks[:, diagonal, diagonal])
                try:
                    inverse = np.linalg.inv(blocks)
                except np.linalg.LinAlgError as error:
                    raise ValueError("Singular vertex patch. Check mesh quality or use direct LU.") from error
                parts.append((row, col, inverse.ravel()))
        row, col, values = (np.concatenate(group) for group in zip(*parts))
        preconditioner = coo_matrix((values, (row, col)), shape=matrix.shape).tocsr()
        del parts, row, col, values

        def record(_):
            """Count inner Arnoldi steps, including incomplete restarts."""
            nonlocal iterations
            iterations += 1

        solution, info = gmres(matrix, rhs, M=preconditioner, restart=min(140, max_iterations), maxiter=max_iterations, rtol=rtol, atol=0.0, callback=record, callback_type="legacy")
        if info and solver == "auto" and len(rhs) < 16000:
            method = "direct"
    if method == "direct":
        solution = spsolve(matrix, rhs, permc_spec="MMD_AT_PLUS_A")
    residual = float(np.linalg.norm(matrix @ solution - rhs) / norm)
    if not np.isfinite(residual) or residual > rtol:
        raise ValueError(f"Maxwell {method} solve missed tolerance after {iterations} iterations (residual {residual:.3g}). Check mesh quality or use direct LU.")
    return solution, residual, method, iterations
