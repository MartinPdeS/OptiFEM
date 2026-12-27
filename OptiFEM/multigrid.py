"""Geometric multigrid for nested scalar simplex spaces."""

import numpy as np
from .space import FunctionSpace
from .core.arrays import _real, _workers
from ._native import ConvergenceError


class GeometricMultigrid:
    """Prepare symmetric V-cycles for scalar reaction-diffusion systems.

    Parameters
    ----------
    coarse : FunctionSpace
        Linear triangular or tetrahedral seed mesh in metres.
    levels : int
        Number of meshes including the seed. Each step marks all cells.
    diffusion, reaction, boundary : array_like
        Nonnegative coefficients on the seed cells or exterior facets,
        inherited by children. The coarse form must be positive definite.
    workers : int
        Native assembly and matrix-free worker count.

    Attributes
    ----------
    space : FunctionSpace
        Finest mesh, used for loads and solutions.
    operator : ElementOperator
        Matrix-free finest operator.
    iterations : int
        Completed iterations in the most recent solve.
    """

    def __init__(self, *, coarse: FunctionSpace, levels: int, diffusion=1, reaction=0, boundary=0, workers: int = 1):
        if coarse.order != 1 or type(levels) is not int or not 2 <= levels <= 16:
            raise ValueError("Provide a linear mesh and 2–16 levels")
        self.iterations = 0
        self.space = coarse
        self.operator = coarse.matrix_free(diffusion=diffusion, reaction=reaction, boundary=boundary, workers=_workers(workers=workers))
        if any(np.any(weights < 0) for weights in self.operator._coefficients) or not any(np.any(weights) for weights in self.operator._coefficients[1:]):
            raise ValueError("Use nonnegative coefficients and a positive reaction or boundary term")
        matrix = coarse.assembly_plan(workers=workers).assemble(diffusion=diffusion, reaction=reaction, boundary=boundary)
        self._coarse = matrix.factorize(method="ldlt")
        self._levels = []
        for _ in range(levels - 1):
            parent = self.space
            self.space = child = parent.refine(marked=np.arange(len(parent.cells)))
            n = len(parent.points)
            if not np.array_equal(child.points[:n], parent.points):
                raise ValueError("Nested refinement must retain the original vertices")
            # Evaluate the P1 parent basis at each new vertex. The transpose
            # of this interpolation restricts residuals, including at walls.
            locations = np.empty(len(child.points), dtype=np.intp)
            for column in child.cells.T:
                locations[column] = child.parent_cells
            nodes = parent.cells[locations[n:]]
            vertices = parent.points[nodes]
            local = np.linalg.solve((vertices[:, 1:] - vertices[:, :1]).transpose(0, 2, 1), (child.points[n:] - vertices[:, 0])[:, :, None])[:, :, 0]
            weights = np.column_stack((1 - local.sum(axis=1), local))
            stiffness, mass, leakage = self.operator._coefficients
            self.operator = child.matrix_free(diffusion=stiffness[child.parent_cells], reaction=mass[child.parent_cells], boundary=leakage[child.parent_facets], workers=workers)
            # A local PSD form of width m is bounded by m times its diagonal.
            diagonal = self.operator.diagonal()
            if np.any(diagonal <= 0):
                raise ValueError("Nonpositive fine-grid diagonal")
            self._levels.append((self.operator, 1 / (nodes.shape[1] * diagonal), n, nodes, weights))

    def _cycle(self, *, level, load):
        """Apply one symmetric cycle with a reused exact coarse factor."""
        if level == 0:
            return self._coarse.solve(rhs=load)
        operator, scale, n, nodes, weights = self._levels[level - 1]
        estimate = scale * load
        residual = load - operator @ estimate
        restricted = residual[:n] + np.bincount(nodes.ravel(), weights=(weights * residual[n:, None]).ravel(), minlength=n)
        update = self._cycle(level=level - 1, load=restricted)
        estimate[:n] += update
        estimate[n:] += np.sum(weights * update[nodes], axis=1)
        return estimate + scale * (load - operator @ estimate)

    def precondition(self, *, residual):
        """Apply one symmetric V-cycle to a real finest-grid residual vector."""
        load = _real(values=residual, name="residual")
        if load.shape != (len(self.space.points),):
            raise ValueError("Provide one residual value per finest node.")
        return self._cycle(level=len(self._levels), load=load)

    def solve(self, *, rhs, operator=None, initial=None, rtol: float = 1e-9, max_iterations: int = 500):
        """Solve by V-cycle preconditioned CG with a true residual check.

        Parameters
        ----------
        rhs : array_like, shape (N,)
            Real load on the finest level.
        operator : ElementOperator, optional
            Updated SPD coefficients on the same finest space. Reuse the
            original hierarchy as a preconditioner for this new operator.
        initial : array_like, optional
            Previous solution on the finest grid for warm starts.
        rtol : float
            Relative Euclidean residual tolerance.
        max_iterations : int
            Maximum CG iterations.

        Returns
        -------
        ndarray
            Finest nodal values, shape (N,).
        """
        load = _real(values=rhs, name="rhs")
        if load.shape != (len(self.space.points),) or not 0 < rtol < 1 or type(max_iterations) is not int or max_iterations < 1:
            raise ValueError("Check load, tolerance and iteration limit")
        operator = self.operator if operator is None else operator
        if getattr(operator, "_space", None) is not self.space or operator._fixed is not None:
            raise ValueError("Expected an unconstrained operator on the finest space.")
        self.iterations = 0
        solution = np.zeros_like(load) if initial is None else _real(values=initial, name="initial").copy()
        if solution.shape != load.shape:
            raise ValueError("Initial solution must match the load.")
        scale = np.max(abs(load))
        if not scale:
            return np.zeros_like(load)
        load = load / scale
        solution /= scale
        residual = load.copy() if initial is None else load - operator @ solution
        target = rtol * np.linalg.norm(load)
        if np.linalg.norm(residual) <= target:
            return scale * solution
        previous = 0.0
        direction = None
        for iteration in range(1, max_iterations + 1):
            correction = self._cycle(level=len(self._levels), load=residual)
            energy = residual @ correction
            direction = correction if direction is None else correction + (energy / previous) * direction
            previous = energy
            product = operator @ direction
            curvature = direction @ product
            if not np.isfinite(curvature) or curvature <= 0 or energy <= 0:
                raise RuntimeError("Multigrid CG requires an SPD form")
            solution += (energy / curvature) * direction
            residual -= (energy / curvature) * product
            self.iterations = iteration
            if np.linalg.norm(residual) <= target:
                residual = load - operator @ solution
                if np.linalg.norm(residual) <= target:
                    return scale * solution
                direction = None
        raise ConvergenceError("Multigrid CG failed to converge")
