"""Model, reusable sparse solve policy, independently checked results and derivatives."""

from dataclasses import dataclass
from math import isfinite
import numpy as np
from ._native import ConvergenceError
from .space import SparseMatrix
from .results import ResultStore
from .optimization import adjoint_gradient
from .observable import observable_sensitivity
from .workflows import connect_physics, coupled_adjoint


def verify_checks(*, values, limits) -> dict:
    """Check nonnegative errors against explicit limits. Missing evidence cannot pass."""
    if not limits:
        raise ValueError("Specify at least one error limit")
    checks = {}
    for key, limit in limits.items():
        if isinstance(limit, bool) or not isfinite(limit) or limit < 0:
            raise ValueError("Expected finite nonnegative tolerances")
        error = values.get(key)
        status = "missing" if error is None else "pass" if isfinite(error) and 0 <= error <= limit else "fail"
        checks[key] = dict(value=float(error) if error is not None and isfinite(error) else None, limit=float(limit), status=status)
    return dict(passed=all(row["status"] == "pass" for row in checks.values()), checks=checks)


class SolverPlan:
    """Analyze and solve one immutable sparse matrix for multiple load vectors.

    Memory is an estimate in bytes. Use an explicit ceiling on shared hosts.
    The Jacobi CG path requires a sufficient SPD test or an explicit SPD contract.
    """

    def __init__(self, matrix, *, memory_bytes=None, accuracy=1e-9, solver="auto", positive=False, max_iterations=500, backend="cpu"):
        from scipy.sparse import csr_matrix

        if not 0 < accuracy < 1 or type(max_iterations) != int or max_iterations < 1 or solver not in {"auto", "cg", "gmres", "lu", "petsc"}:
            raise ValueError("Invalid accuracy, iteration limit or solver")
        if backend not in ("cpu", "auto", "cuda", "metal"):
            raise ValueError("Invalid compute backend")
        if memory_bytes is None:
            try:
                import psutil

                memory_bytes = int(psutil.virtual_memory().available * 0.4)
            except ImportError:
                memory_bytes = 512 * 1024**2
        if type(memory_bytes) != int or memory_bytes <= 0:
            raise ValueError("Expected positive byte budget")
        a = matrix.to_scipy() if isinstance(matrix, SparseMatrix) else csr_matrix(matrix, copy=True)
        a = a.astype(np.complex128 if np.iscomplexobj(a.data) else np.float64, copy=False)
        a.sum_duplicates()
        a.eliminate_zeros()
        a.sort_indices()
        n = a.shape[0]
        if n == 0 or a.shape != (n, n) or not np.isfinite(a.data).all():
            raise ValueError("Expected finite nonempty square operator")
        size = a.data.nbytes + a.indices.nbytes + a.indptr.nbytes
        width = a.dtype.itemsize
        if 5 * size + 8 * n * width > memory_bytes:
            raise MemoryError("Insufficient budget for sparse operator analysis")
        symmetric = (a - a.conj().T).nnz == 0
        diagonal = a.diagonal()
        sums = np.asarray(abs(a).sum(axis=1)).ravel()
        lower = float(np.min(diagonal.real - (sums - abs(diagonal))))
        if n <= 256 and symmetric and 5 * size + 4 * n * n * width <= memory_bytes:
            positive = bool(np.linalg.eigvalsh(a.toarray())[0] > 0)
        spd = bool(symmetric and (positive or lower > 0) and np.all(diagonal.real > 0))
        if solver == "cg" and not spd:
            raise ValueError("CG requires a positive definite Hermitian system")
        costs = {"cg": 6 * size + 12 * n * width, "gmres": 6 * size + 48 * n * width, "lu": int(6 * size + max(8, n**0.4) * size + 8 * n * width), "petsc": 8 * size + 64 * n * width}
        choices = ["cg", "gmres", "lu"] if spd and not np.iscomplexobj(a.data) else ["gmres", "lu"]
        if n < 4096 and backend in ("cpu", "auto"):
            choices = ["lu", *choices[:-1]]
        if solver != "auto":
            choices = [solver]
        if backend in ("metal", "cuda"):
            if "cg" not in choices or np.iscomplexobj(a.data):
                raise ValueError("Device plan requires real SPD CG")
            choices = ["cg"]
        self.methods = [m for m in choices if costs[m] <= memory_bytes]
        if not self.methods:
            raise MemoryError("No compatible solver fits the estimated memory budget")
        self.info = dict(size=n, hermitian=bool(symmetric), positiveDefinite=spd, conditionUpperBound=float(sums.max() / lower) if lower > 0 and symmetric else None, estimatedBytes=costs, budgetBytes=memory_bytes, methods=self.methods)
        self.source = matrix
        self._matrix = a
        self.accuracy = accuracy
        self.limit = max_iterations
        self.backend = backend
        self._prepared = {}
        self.attempts = []

    def solve(self, rhs, *, adjoint=False):
        """Return x only after checking ||Ax-b||/||b|| on the original operator."""
        from scipy.sparse.linalg import gmres, splu, LinearOperator

        a = self._matrix
        b = np.asarray(rhs)
        if b.shape != (a.shape[0],) or not np.isfinite(b).all() or (np.iscomplexobj(b) and not np.iscomplexobj(a.data)):
            raise ValueError("Use a compatible finite load vector, promoting the matrix for complex loads")
        b = b.astype(a.dtype)
        op = a.conj().T.tocsr() if adjoint and not self.info["hermitian"] else a
        self.attempts = []
        for method in self.methods:
            trial = dict(method=method, reused=method in self._prepared)
            self.attempts.append(trial)
            try:
                if method == "lu":
                    if method not in self._prepared:
                        self._prepared[method] = splu(a.tocsc())
                    x = self._prepared[method].solve(b, trans="H" if adjoint else "N")
                elif method == "cg":
                    if np.iscomplexobj(a.data):
                        from scipy.sparse.linalg import cg

                        x, code = cg(op, b, M=LinearOperator(op.shape, matvec=lambda v: v / op.diagonal(), dtype=a.dtype), rtol=self.accuracy, maxiter=self.limit)
                        if code:
                            raise ConvergenceError(f"CG exit {code}")
                    else:
                        if method not in self._prepared:
                            coo = a.tocoo()
                            native = SparseMatrix.from_coo(size=len(b), rows=coo.row, columns=coo.col, values=coo.data)
                            self._prepared[method] = native.factorize(method="cg", preconditioner="jacobi", backend=self.backend, rtol=self.accuracy, max_iterations=self.limit)
                        x = self._prepared[method].solve(rhs=b)
                        trial["backend"] = self._prepared[method].backend
                elif method == "gmres":
                    d = op.diagonal()
                    pre = LinearOperator(op.shape, matvec=lambda v, d=d: v / d, dtype=a.dtype) if np.all(d != 0) else None
                    history = []
                    x, code = gmres(op, b, rtol=self.accuracy, atol=0, restart=30, maxiter=self.limit, M=pre, callback=history.append, callback_type="legacy")
                    trial.update(iterations=len(history), preconditioner="jacobi" if pre is not None else "none")
                    if code:
                        raise ConvergenceError(f"GMRES exit {code}")
                else:
                    from petsc4py import PETSc

                    if not np.can_cast(a.dtype, PETSc.ScalarType) or max(op.shape[0], op.nnz) > np.iinfo(PETSc.IntType).max:
                        raise ValueError("PETSc scalar or index type is incompatible")
                    mat = PETSc.Mat().createAIJ(size=op.shape, csr=(op.indptr.astype(PETSc.IntType), op.indices.astype(PETSc.IntType), op.data.astype(PETSc.ScalarType)), comm=PETSc.COMM_SELF)
                    ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
                    load = PETSc.Vec().createWithArray(b.copy(), comm=PETSc.COMM_SELF)
                    solution = load.duplicate()
                    try:
                        ksp.setOperators(mat)
                        ksp.setType("cg" if self.info["positiveDefinite"] else "gmres")
                        ksp.getPC().setType("jacobi")
                        ksp.setTolerances(rtol=self.accuracy, max_it=self.limit)
                        ksp.solve(load, solution)
                        if ksp.getConvergedReason() <= 0:
                            raise ConvergenceError("PETSc failed to converge")
                        x = solution.getArray().copy()
                    finally:
                        for resource in (ksp, solution, load, mat):
                            resource.destroy()
                norm = np.linalg.norm(b)
                residual = float(np.linalg.norm(op @ x - b) / (norm if norm else 1))
                if not np.isfinite(residual) or not np.isfinite(norm) or residual > self.accuracy:
                    raise ConvergenceError(f"Residual check failed: {residual}")
                trial["residual"] = residual
                return x
            except (RuntimeError, ConvergenceError, np.linalg.LinAlgError) as error:
                self._prepared.pop(method, None)
                trial["error"] = str(error)
        raise ConvergenceError(f"All admitted solvers failed: {self.attempts}")


@dataclass
class StudyResult:
    """Named numerical fields and reviewable evidence for an accepted solution."""

    fields: dict
    units: dict
    diagnostics: dict
    space: object = None
    plan: object = None
    system: object = None
    state: object = None

    def verify(self, *, limits=None, errors=None):
        values = dict(errors or {})
        values.update(self.diagnostics["errors"])
        return verify_checks(values=values, limits=self.diagnostics["limits"] if limits is None else limits)

    def gradient(self, **kwargs):
        """Differentiate a real objective using supplied residual or block pullbacks."""
        if self.plan is not None:
            return adjoint_gradient(solve_adjoint=lambda v: self.plan.solve(v, adjoint=True), **kwargs)
        return coupled_adjoint(system=self.system, state=self.state, **kwargs)

    def export(self, path):
        """Atomically publish a binary snapshot."""
        with ResultStore(path, create=True, metadata=self.diagnostics) as store:
            if self.space is not None:
                store.mesh(self.space.points, self.space.cells)
            for name, data in self.fields.items():
                store.put(name, np.atleast_1d(data), unit=self.units[name], location="node" if self.space is not None else "sample")

    def compare(self, reference, *, field="solution", **options):
        from .exchange import compare

        if self.space is None:
            raise ValueError("Specify an explicit mesh for a multimesh comparison")
        return compare(space=self.space, values=self.fields[field], reference=reference, **options)


class Model:
    """Reusable assembled linear model or coupled physics graph in SI coordinates."""

    def __init__(self, *, matrix=None, space=None, unit="1", blocks=None, links=None, meshes=None, workers=1):
        if (matrix is None) == (blocks is None):
            raise ValueError("Provide either an assembled matrix or a physics graph")
        if space is not None and (matrix is None or len(space.points) != matrix.shape[0]):
            raise ValueError("Expected one unknown per node")
        self.space = space
        self.unit = unit
        self.matrix = matrix
        self.system = None if blocks is None else connect_physics(blocks=blocks, links=links or {}, meshes=meshes, workers=workers)
        self.units = {} if blocks is None else {k: b.unit for k, b in blocks.items()}

    def solve(self, rhs=None, *, solver="auto", accuracy=1e-9, **options):
        if self.system is not None:
            if rhs is not None:
                raise ValueError("Pass named initial fields for coupled systems")
            state = self.system.solve(method="anderson" if solver == "auto" else solver, rtol=accuracy, **options)
            diagnostics = dict(errors={"scaledDefect": max(state.history[-1].values())}, limits={"scaledDefect": 1.0}, iterations=len(state.history))
            return StudyResult(state.fields, self.units, diagnostics, system=self.system, state=state)
        plan = SolverPlan(self.matrix, solver=solver, accuracy=accuracy, **options)
        x = plan.solve(rhs)
        diagnostics = dict(errors={"residual": plan.attempts[-1]["residual"]}, limits={"residual": accuracy}, attempts=plan.attempts, plan=plan.info)
        return StudyResult({"solution": x}, {"solution": self.unit}, diagnostics, self.space, plan)

    def affine_gradient(self, result, *, objective, operators, loads=None, direct=None):
        """Automatic implicit derivatives of Re(objectiveᴴ x) for affine A(p)x=b(p).

        Supply named coefficient matrices dA/dp and optional db/dp. One
        transposed solve covers all parameters without constructing a Jacobian.
        """
        if result.plan is None or result.space is not self.space or result.plan.source is not self.matrix:
            raise ValueError("Expected this model's linear solution")
        loads = {} if loads is None else loads
        direct = {} if direct is None else direct
        names = list(dict.fromkeys([*operators, *loads, *direct]))
        x = result.fields["solution"]
        if not names or any(a.shape != (len(x), len(x)) for a in operators.values()) or any(np.shape(v) != x.shape for v in loads.values()):
            raise ValueError("Check derivative dimensions")
        gradient = result.gradient(state_gradient=objective, direct=[direct.get(k, 0) for k in names], residual_pullback=lambda dual: np.array([(np.vdot(dual, operators[k] @ x) if k in operators else 0) - (np.vdot(dual, loads[k]) if k in loads else 0) for k in names]))
        return dict(zip(names, gradient.tolist(), strict=True))

    @staticmethod
    def sensitivity(**options):
        """Run named step-convergence checks for arbitrary deterministic forward callbacks."""
        return observable_sensitivity(**options)
