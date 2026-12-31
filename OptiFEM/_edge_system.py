"""Sparse direct and vertex-patch Krylov solves for 3D Maxwell systems."""

import numpy as np
from . import _native
from .core.arrays import _workers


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


def plan_scattering_solver(*, unknowns, order) -> str:
    """Choose a first attempt for fitted scattering meshes.

    Parameters
    ----------
    unknowns : int
        Number of free edge unknowns.
    order : int
        Linear (1) or enriched (2) elements.

    Returns
    -------
    str
        Direct LU, two-sweep flexible GMRES or single-basis GMRES.
        Below 16000 unknowns automatic solves can retry with LU.
    """
    if type(unknowns) not in (int, np.int64, np.int32) or unknowns < 0 or order not in (1, 2):
        raise ValueError("Check free unknown count and element order.")
    if order == 1 and 4096 <= unknowns < 16000:
        return "fgmres"
    return "direct" if unknowns < 10000 else "iterative"


def solve_edges(*, points=None, local, rhs, cells, dofs, solver, rtol, max_iterations, restart, workers, pattern=None, scattering=False):
    """Assemble free edge blocks and check the original system after each cycle.

    Parameters
    ----------
    points : ndarray, optional
        Vertex coordinates (N, 3) in m for auxiliary-space interpolation.
    local : ndarray or None
        Complex cell blocks (T, D, D), omitted for a uniform background.
    rhs, cells, dofs : ndarray
        Free load (N,), tetrahedra (T, 4) and numbering (T, D), with -1 fixed.
    scattering : bool
        Use the scattering-specific policy for automatic selection.
    pattern : EdgePattern, optional
        Immutable row layout for repeated solves on the same free edges.
    solver : str
        Direct, iterative, flexible GMRES or automatic selection.
    rtol : float
        Relative Euclidean residual tolerance.
    max_iterations, restart, workers : int
        Total step budget, Krylov dimension and thread limit.

    Returns
    -------
    tuple
        Coefficients, true residual history, iteration count and method.
    """
    if solver not in ("auto", "direct", "iterative", "fgmres", "matrix_free", "auxiliary", "mpi", "mpi_cuda") or not 0 < rtol < 1:
        raise ValueError("Check Maxwell solver and tolerance.")
    if any(type(value) is not int or not 1 <= value <= np.iinfo(np.int32).max for value in (max_iterations, restart)):
        raise ValueError("Iteration limit and restart must be positive 32-bit integers.")
    workers = _workers(workers=workers)
    if solver == "auxiliary" and (points is None or dofs.shape[1] != 6):
        raise ValueError("Auxiliary GMRES requires first-order tetrahedral edges.")
    if not np.any(rhs):
        return np.zeros_like(rhs), [0.0], 0, "zero"
    method = ("iterative" if len(rhs) >= 10000 else "direct") if solver == "auto" else solver
    if solver == "auto" and scattering:
        method = plan_scattering_solver(unknowns=len(rhs), order=1 if dofs.shape[1] == 6 else 2)
    if method in ("mpi", "mpi_cuda"):
        from mpi4py import MPI
        from .parallel_edges import solve_partitioned

        return solve_partitioned(local=local, dofs=dofs, rhs=rhs, rtol=rtol, restart=restart, max_iterations=max_iterations, comm=MPI.COMM_WORLD, device=method == "mpi_cuda")
    if method == "auxiliary":
        from .auxiliary import auxiliary_gmres

        return auxiliary_gmres(points=points, cells=cells, dofs=dofs, local=local, rhs=rhs, rtol=rtol, restart=restart, max_iterations=max_iterations)
    return _native.solve_edges(local.reshape(len(cells), -1), cells, dofs, rhs, method, rtol, max_iterations, restart, workers, solver == "auto" and len(rhs) < 16000, pattern)
