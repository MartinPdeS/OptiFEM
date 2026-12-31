"""Small- and finite-strain isotropic mechanics on tetrahedra, in SI units."""

from dataclasses import dataclass
import numpy as np
from .forms import AffineElements
from .mixed import MixedSpace, ConstrainedSystem
from .space import FunctionSpace, SparseMatrix
from .core.arrays import _magnitude, _real, _numeric, _workers
from ._native import ConvergenceError


@dataclass(frozen=True)
class ElasticResult:
    """Nodal displacement (N,3) in m, stress (T,3,3) and von Mises (T,) in Pa, nodal residual forces (N,3) in N."""

    displacement: np.ndarray
    stress: np.ndarray
    von_mises: np.ndarray
    reactions: np.ndarray


class ElasticSolid:
    """Prepare a clamped, isotropic solid for repeated static or modal studies.

    Parameters
    ----------
    space : FunctionSpace
        Linear tetrahedra in metres.
    young : array_like
        Positive Young modulus in Pa, scalar or one per cell.
    poisson : array_like
        Poisson ratio in (-1, 0.5), scalar or one per cell.
    clamp : str
        Exterior plane with zero displacement.
    method : str
        "direct" for static or modal analysis, "cg" for matrix-free statics.
        Use "ldlt" for symmetric direct P1 statics with block assembly.
        Use "nonlinear" to skip the small-strain factorization and allow P2 tetrahedra.
    workers : int
        Native threads for matrix-free element products.
    rtol : float
        Relative free-force residual tolerance for CG.
    """

    def __init__(self, *, space: FunctionSpace, young, poisson, clamp: str, method: str = "direct", workers: int = 1, rtol: float = 1e-9):
        young = _magnitude(young, "Pa")
        poisson = _magnitude(poisson, "dimensionless")
        if space.points.shape[1] != 3 or (space.order == 2 and method != "nonlinear"):
            raise ValueError("Use linear tetrahedra or choose nonlinear for quadratic tetrahedra")
        self.space = space
        count = len(space.cells)
        modulus, ratio = (np.broadcast_to(np.asarray(x, dtype=float), (count,)) for x in (young, poisson))
        if not (np.all(np.isfinite(modulus) & (modulus > 0)) and np.all((ratio > -1) & (ratio < 0.5))):
            raise ValueError("Require positive finite Young modulus and -1 < Poisson ratio < 0.5")
        self.mu = modulus / (2 * (1 + ratio))
        self.lam = 2 * self.mu * ratio / (1 - 2 * ratio)
        self.fields = MixedSpace(space=space, fields={"u": 3})
        self.indices = self.fields.dofs(field="u")
        nodes = np.unique(space.boundary_facets[space.face_indices(name=clamp)])
        if len(nodes) < 3:
            raise ValueError("Clamp requires a boundary face")
        self.fixed = self.indices[nodes].ravel()
        if space.order == 2:
            corners = space.points[space.cells[:, :4]]
            inverse = np.linalg.inv(corners[:, 1:] - corners[:, :1])
            gradients = np.concatenate((-inverse.sum(axis=2, keepdims=True), inverse), axis=2).transpose(0, 2, 1)
        else:
            elements = AffineElements(space=space)
            gradients = elements.gradients
        if method not in ("direct", "ldlt", "cg", "nonlinear") or not 0 < rtol < 1:
            raise ValueError("Choose direct, ldlt, nonlinear or cg and a tolerance in (0,1)")
        self.workers = _workers(workers=workers)
        self.rtol = rtol
        self.iterations = 0
        self.method = method
        self.gradients = np.ascontiguousarray(gradients)
        if method == "nonlinear":
            return
        if method == "ldlt":
            # MixedSpace orders displacement by component. Assemble one 4x4
            # block per cell at a time instead of scattering the full 12x12.
            blocks = []
            for i in range(3):
                row = []
                for j in range(3):
                    tensor = np.zeros((count, 3, 3))
                    if i == j:
                        tensor += self.mu[:, None, None] * np.eye(3)
                    tensor[:, i, j] += self.lam
                    tensor[:, j, i] += self.mu
                    row.append(elements.tensor_stiffness(tensor=tensor))
                blocks.append(row)
            self.matrix = SparseMatrix.from_blocks(blocks=blocks)
            self.system = ConstrainedSystem(matrix=self.matrix, dofs=self.fixed, method="ldlt")
            return
        if method == "cg":
            self.clamped = nodes
            # Diagonal 3x3 blocks of the vector elasticity operator.
            blocks = np.zeros((len(space.points), 3, 3))
            for vertex in range(4):
                g = gradients[:, vertex]
                diagonal = (self.mu * np.sum(g * g, axis=1))[:, None, None] * np.eye(3)
                diagonal += (self.lam + self.mu)[:, None, None] * g[:, :, None] * g[:, None, :]
                np.add.at(blocks, space.cells[:, vertex], space.measures[:, None, None] * diagonal)
            self.inverse = np.linalg.inv(blocks)
            self.inverse[nodes] = 0
            return
        basis = np.einsum("ai,tnj->tanij", np.eye(3), gradients).reshape(count, 12, 3, 3)
        self.strain = (basis + basis.swapaxes(-1, -2)) / 2
        divergence = np.trace(self.strain, axis1=-2, axis2=-1)
        local = 2 * self.mu[:, None, None] * np.einsum("tpij,tqij->tpq", self.strain, self.strain) + self.lam[:, None, None] * divergence[:, :, None] * divergence[:, None, :]
        self.matrix = self.fields.assemble(blocks={("u", "u"): local * space.measures[:, None, None]})
        self.system = ConstrainedSystem(matrix=self.matrix, dofs=self.fixed)

    def solve(self, *, temperature_change=0.0, expansion=0.0, tractions=None, imposed_strain=None, body_force=None, nodal_force=None) -> ElasticResult:
        """Solve static equilibrium with thermal strain and surface loading.

        Parameters
        ----------
        temperature_change, expansion : array_like
            Change from stress-free temperature (K) and expansion (1/K), scalar or per cell.
        tractions : dict, optional
            Exterior plane names mapped to constant three-component tractions in Pa.
        imposed_strain : array_like, optional
            Additional symmetric stress-free strain (3,3) or (T,3,3).
        body_force : array_like, optional
            Uniform (3,) or cellwise (T,3) force density in N/m³.
        nodal_force : array_like, optional
            Assembled forces in N at each node, shape (N,3), including constrained nodes.

        Returns
        -------
        ElasticResult
            SI fields on the original mesh.
        """
        if self.method == "nonlinear":
            raise ValueError("Use finite_strain for a nonlinear solid")
        temperature_change = _magnitude(temperature_change, "K", difference=True)
        expansion = _magnitude(expansion, "1/K")
        imposed_strain = _magnitude(imposed_strain, "dimensionless")
        body_force = _magnitude(body_force, "N/m**3")
        nodal_force = _magnitude(nodal_force, "N")
        mesh = self.space
        change, alpha = (np.broadcast_to(np.asarray(x, float), (len(mesh.cells),)) for x in (temperature_change, expansion))
        free = (alpha * change)[:, None, None] * np.eye(3)
        if imposed_strain is not None:
            extra = np.asarray(imposed_strain, float)
            if extra.shape not in ((3, 3), free.shape) or not np.allclose(extra, extra.swapaxes(-1, -2), atol=0):
                raise ValueError("Expected symmetric imposed strain tensors")
            free += extra
        if not np.isfinite(free).all():
            raise ValueError("Nonfinite initial strain")
        local = np.einsum("tnj,tij->tin", self.gradients, self._stress(strain=free)).reshape(len(mesh.cells), 12) * mesh.measures[:, None]
        rhs = self.fields.assemble_load(blocks={"u": local})
        if body_force is not None:
            force = _real(values=body_force, name="body_force")
            if force.shape not in ((3,), (len(mesh.cells), 3)):
                raise ValueError("Expected a uniform or cellwise body force vector")
            np.add.at(rhs, self.indices[mesh.cells], (force * mesh.measures[:, None])[:, None, :] / 4)
        if nodal_force is not None:
            force = _real(values=nodal_force, name="nodal_force")
            if force.shape != mesh.points.shape:
                raise ValueError("Expected one force vector per node")
            rhs[self.indices] += force
        for face, traction in (tractions or {}).items():
            traction = _magnitude(traction, "Pa")
            facets = mesh.face_indices(name=face)
            if not len(facets) or np.shape(traction) != (3,) or not np.all(np.isfinite(traction)):
                raise ValueError("Expected a surface and a finite traction vector")
            np.add.at(rhs, self.indices[mesh.boundary_facets[facets]], mesh.boundary_measures[facets, None, None] * np.asarray(traction) / 3)
        if self.method in ("direct", "ldlt"):
            result = self.system.solve(rhs=rhs)
            displacement = result.values[self.indices]
            reactions = result.residual[self.indices]
        else:
            load = np.ascontiguousarray(rhs[self.indices])
            displacement = np.zeros_like(load)
            residual = load.copy()
            residual[self.clamped] = 0
            target = self.rtol * np.sqrt(np.sum(residual**2))
            self.iterations = 0
            previous = 0.0
            direction = None
            while np.sqrt(np.sum(residual**2)) > target:
                if self.iterations >= min(10000, load.size):
                    raise ConvergenceError("Elastic CG did not converge")
                scaled = np.einsum("nij,nj->ni", self.inverse, residual)
                energy = np.sum(residual * scaled)
                direction = scaled if direction is None else scaled + (energy / previous) * direction
                previous = energy
                product = self._product(displacement=direction)
                curvature = np.sum(direction * product)
                if not np.isfinite(curvature) or curvature <= 0:
                    raise RuntimeError("Elastic CG breakdown")
                step = energy / curvature
                displacement += step * direction
                residual -= step * product
                residual[self.clamped] = 0
                self.iterations += 1
            reactions = self._product(displacement=displacement) - load
            residual = reactions.copy()
            residual[self.clamped] = 0
            if not np.all(np.isfinite(residual)) or np.sqrt(np.sum(residual**2)) > target:
                raise RuntimeError("Elastic CG failed the free-force residual check")
        gradient = np.einsum("tni,tnj->tij", displacement[mesh.cells], self.gradients)
        strain = (gradient + gradient.swapaxes(1, 2)) / 2
        stress = self._stress(strain=strain - free)
        deviator = stress - np.trace(stress, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
        return ElasticResult(displacement, stress, np.sqrt(1.5 * np.sum(deviator**2, axis=(1, 2))), reactions)

    def _product(self, *, displacement):
        """Apply the isotropic stiffness without storing element matrices."""
        return self.space._space.elastic_product(self.gradients.reshape(-1, 12), self.mu, self.lam, displacement, self.workers)

    def actuator(self, *, electric_field, piezoelectric) -> ElasticResult:
        """Compute the one-way converse piezoelectric response.

        Parameters
        ----------
        electric_field : array_like
            Prescribed field (V/m), shape (3,) or (cells,3).
        piezoelectric : array_like
            Strain tensor per electric field (m/V), shape (3,3,3) or
            (cells,3,3,3). The first two axes use tensor shear strain,
            the last is the field direction.

        Returns
        -------
        ElasticResult
            Elastic response with prescribed field and no electrical feedback.
        """
        electric_field = _magnitude(electric_field, "V/m")
        piezoelectric = _magnitude(piezoelectric, "m/V")
        field = _real(values=electric_field, name="electric_field")
        tensor = _real(values=piezoelectric, name="piezoelectric")
        count = len(self.space.cells)
        if field.shape not in ((3,), (count, 3)) or tensor.shape not in ((3, 3, 3), (count, 3, 3, 3)):
            raise ValueError("Check field and piezoelectric tensor dimensions")
        return self.solve(imposed_strain=np.einsum("...ijk,...k->...ij", tensor, field))

    def _stress(self, *, strain):
        """Apply the isotropic Hooke law at each cell."""
        return 2 * self.mu[:, None, None] * strain + self.lam[:, None, None] * np.trace(strain, axis1=1, axis2=2)[:, None, None] * np.eye(3)

    def modes(self, *, density: float, count: int = 3, tolerance: float = 1e-7, iterations: int = 100):
        """Find clamped vibration modes by block inverse iteration.

        Parameters
        ----------
        density : float
            Uniform mass density in kg/m³.
        count, iterations : int
            Requested modes and maximum iterations.
        tolerance : float
            Relative free-force residual threshold.

        Returns
        -------
        tuple
            Frequencies (Hz) and mass-normalized displacement shapes (N,3,count).
        """
        density = _magnitude(density, "kg/m**3")
        if self.method != "direct":
            raise ValueError("Modes require the direct method")
        n = self.indices.size
        active = n - len(self.fixed)
        if not 0 < count <= active or not np.isfinite(density) or density <= 0 or not 0 < tolerance < 1:
            raise ValueError("Invalid mode count, tolerance or density")
        size = min(active, count + 6)
        mass = self.space.mass(coefficient=density)
        vectors = np.random.default_rng(42).normal(size=(n, size))
        vectors[self.fixed] = 0
        for _ in range(iterations):
            weighted = (mass @ vectors[self.indices].reshape(-1, 3 * size)).reshape(-1, 3, size)
            rhs = np.empty_like(vectors)
            rhs[self.indices] = weighted
            trial = np.linalg.qr(self.system.solve(rhs=rhs).values)[0]
            weighted = (mass @ trial[self.indices].reshape(-1, 3 * size)).reshape(-1, 3, size)
            rhs[self.indices] = weighted
            scale = np.linalg.inv(np.linalg.cholesky(trial.T @ rhs)).T
            stiffness = self.matrix @ trial
            eigenvalues, rotation = np.linalg.eigh(scale.T @ (trial.T @ stiffness) @ scale)
            transform = scale @ rotation
            vectors = trial @ transform
            force = (rhs @ transform[:, :count]) * eigenvalues[:count]
            force[self.fixed] = 0
            error = stiffness @ transform[:, :count] - force
            error[self.fixed] = 0
            if np.all(np.linalg.norm(error, axis=0) <= tolerance * np.linalg.norm(force, axis=0)):
                return np.sqrt(eigenvalues[:count]) / (2 * np.pi), vectors[self.indices, :count]
        raise ConvergenceError("Mechanical modes did not converge")

    def harmonic(self, *, forces, frequency, density, loss=0.0):
        """Return complex displacement (N,3) in metres under exp(-i omega t).

        Parameters
        ----------
        forces : array_like
            Nodal force amplitudes (N,3) in N.
        frequency, density, loss : float
            Frequency in Hz, mass density in kg/m³ and dimensionless
            structural loss factor. Requires the direct formulation.
        """
        forces = _magnitude(forces, "N")
        frequency = _magnitude(frequency, "Hz")
        density = _magnitude(density, "kg/m**3")
        loss = _magnitude(loss, "dimensionless")
        force = _numeric(values=forces, name="forces")
        if self.method != "direct" or force.shape != self.space.points.shape or not (0 <= frequency < np.inf and 0 < density < np.inf and 0 <= loss < np.inf):
            raise ValueError("Check load, loss, frequency, density and choose direct elasticity")
        mass = self.space.mass(coefficient=density)
        zero = mass * 0.0
        inertia = SparseMatrix.from_blocks(blocks=[[mass if i == j else zero for i in range(3)] for j in range(3)])
        operator = self.matrix * (1 - 1j * loss) - inertia * (2 * np.pi * frequency) ** 2
        response = ConstrainedSystem(matrix=operator, dofs=self.fixed).solve(rhs=force.T.ravel())
        return response.values[self.indices]

    def buckling(self, *, stress, count=1):
        """Find linear buckling multipliers of a given equilibrium prestress.

        Parameters
        ----------
        stress : array_like
            Symmetric tensile-positive (T,3,3) reference stress in Pa.
        count : int
            Number of positive factors.

        Returns
        -------
        tuple
            Critical factors and displacement shapes (N,3,count) of a
            small direct model. Follower loads are excluded.
        """
        stress = _magnitude(stress, "Pa")
        sigma = _real(values=stress, name="stress")
        if self.method != "direct" or self.indices.size > 2000 or sigma.shape != (len(self.space.cells), 3, 3) or not np.allclose(sigma, sigma.transpose(0, 2, 1)) or type(count) is not int or count < 1:
            raise ValueError("Use direct elasticity with up to 2000 unknowns and symmetric cell stresses")
        free = np.setdiff1d(np.arange(self.indices.size), self.fixed)
        inv = np.linalg.inv(np.linalg.cholesky(self.matrix.toarray()[np.ix_(free, free)]))
        geometric = AffineElements(space=self.space).tensor_stiffness(tensor=sigma).toarray()
        matrix = np.kron(np.eye(3), geometric)[np.ix_(free, free)]
        values, vectors = np.linalg.eigh(-inv @ matrix @ inv.T)
        if count > len(values) or values[-count] <= 1e-12 * np.max(abs(values)):
            raise ValueError("Insufficient compressive modes")
        modes = np.zeros((self.indices.size, count))
        modes[free] = inv.T @ vectors[:, -count:][:, ::-1]
        return 1 / values[-count:][::-1], modes[self.indices]

    def finite_strain(self, *, forces, wall=None, steps=4, iterations=30, continuation="auto", history=None, linear_solver="direct", stability=False):
        """Compressible neo-Hookean equilibrium with optional plane contact.

        Parameters
        ----------
        forces : array_like
            Fixed nodal loads (N,3) in N in the reference configuration.
        wall : tuple, optional
            (unit normal, offset in m, penalty in Pa/m). Exterior nodes
            must satisfy normal dot position <= offset. The frictionless
            penalty permits finite penetration.
        steps, iterations : int
            Initial increment count and nominal Newton budget. Improving solves
            may use up to twice this budget. Failed steps are cut back.
        continuation : {"auto", "load", "arc"}
            Automatic pseudo-arclength recovery, adaptive load control, or
            pseudo-arclength after the first equilibrium. Only a converged
            full-load state is returned. Equilibrium does not imply stability.
        history : list, optional
            Append each attempt with load fraction, acceptance, damping and
            residual norms relative to the full free-node force norm.
        linear_solver : {"direct", "gmres"}
            Sparse LU or restarted GMRES with overlapping Schwarz subdomains.
            GMRES requires SciPy.
        stability : bool
            Record the smallest constrained tangent eigenvalue (N/m) at
            each equilibrium. Requires history and SciPy. Compare signs
            on a fixed mesh. The magnitude depends on nodal scaling.

        Returns
        -------
        ElasticResult
            Displacement, Cauchy stress, von Mises stress and support
            reactions. Use moderate compressibility to avoid P1 locking.
        """
        forces = _magnitude(forces, "N")
        force = _real(values=forces, name="forces")
        mesh = self.space
        if force.shape != mesh.points.shape or type(steps) is not int or steps < 1 or type(iterations) is not int or iterations < 1:
            raise ValueError("Check force and Newton controls")
        if linear_solver not in ("direct", "gmres") or type(stability) is not bool or (stability and history is None):
            raise ValueError("Choose direct or gmres and provide history for stability monitoring")
        if stability or linear_solver == "gmres":
            from importlib.util import find_spec

            if find_spec("scipy") is None:
                raise ValueError("GMRES and stability monitoring require OptiFEM[scipy]")
        partitions = None
        if linear_solver == "gmres":
            # Split the widest axis at each median so local solves stay compact.
            groups = [np.arange(len(mesh.points))]
            labels = np.empty(len(mesh.points), dtype=int)
            tag = 0
            while groups:
                group = groups.pop()
                if len(group) <= 600:
                    labels[group] = tag
                    tag += 1
                    continue
                axis = np.argmax(np.ptp(mesh.points[group], axis=0))
                groups.extend(np.array_split(group[np.argsort(mesh.points[group, axis], kind="stable")], 2))
            prolong = None
            if mesh.order == 2:
                from scipy.sparse import csr_matrix, kron

                # Embed P1 displacements by averaging endpoint values on every edge.
                # Remove clamped coordinates from both spaces before restriction.
                vertices = np.unique(mesh.cells[:, :4])
                midpoints, first = np.unique(mesh.cells[:, 4:].ravel(), return_index=True)
                edges = np.array([[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]])
                ends = mesh.cells[(first // 6)[:, None], edges[first % 6]].ravel()
                rows = np.r_[vertices, np.repeat(midpoints, 2)]
                columns = np.searchsorted(vertices, np.r_[vertices, ends])
                entries = np.r_[np.ones(len(vertices)), np.full(len(ends), 0.5)]
                basis = csr_matrix((entries, (rows, columns)), shape=(len(mesh.points), len(vertices)))
                free = np.setdiff1d(np.arange(force.size), self.fixed)
                active = np.isin(self.indices[vertices].T.ravel(), free)
                prolong = kron(np.eye(3), basis, format="csr")[free, :][:, active]
            partitions = np.tile(labels, 3), prolong
        areas = mesh.integral_weights(boundary=True)
        if mesh.order == 2:
            # Degree-two boundary quadrature samples contact at the three edge midpoints.
            areas = np.maximum(areas, 0)
        if wall is not None:
            normal, offset, penalty = wall
            offset = _magnitude(offset, "m")
            penalty = _magnitude(penalty, "Pa/m")
            normal = _real(values=normal, name="normal")
            if normal.shape != (3,) or not np.isclose(normal @ normal, 1) or not np.isfinite(offset) or not 0 < penalty < np.inf or np.max(mesh.points @ normal) > offset:
                raise ValueError("Check contact data and initial clearance")
        if continuation not in ("auto", "load", "arc") or (history is not None and not isinstance(history, list)):
            raise ValueError("Choose auto, load or arc continuation and a list for history")
        mu = self.mu[:, None, None]
        lam = self.lam[:, None, None]
        volume = mesh.measures[:, None, None]
        gradients = self.gradients
        vector = force.T.ravel()
        rule = [None] if mesh.order == 1 else 0.25 + (np.eye(4) - 0.25) / np.sqrt(5)

        def evaluate(values, factor, tangent):
            """Assemble total Lagrangian forces and consistent material tangent."""
            trial = values[self.indices]
            local_motion = trial[mesh.cells]
            width = 3 * mesh.cells.shape[1]
            local = np.zeros((len(mesh.cells), width))
            stress = np.zeros((len(mesh.cells), 3, 3))
            if tangent:
                blocks = np.zeros((len(mesh.cells), width, width))
            # The symmetric four-point rule is exact for the undeformed P2 tangent.
            for barycentric in rule:
                grad = gradients if barycentric is None else _shape_gradients(gradients, barycentric)
                state = _material_state(local_motion, grad, mu, lam)
                if state is None:
                    return None
                F, inverse, J, coefficient, P = state
                stress += (P @ F.transpose(0, 2, 1)) / J
                local += (P @ grad.transpose(0, 2, 1)).reshape(-1, width)
                if tangent:
                    projected = inverse @ grad.transpose(0, 2, 1)
                    cell = np.einsum("ij,tab->tiajb", np.eye(3), mu * (grad @ grad.transpose(0, 2, 1)))
                    cell += np.einsum("tia,tjb->tiajb", lam * projected, projected)
                    cell += np.einsum("tib,tja->tiajb", coefficient * projected, projected)
                    blocks += cell.reshape(-1, width, width)
            residual = self.fields.assemble_load(blocks={"u": local * (volume[:, 0] / len(rule))}) - factor * vector
            matrix = None
            if tangent:
                blocks *= volume / len(rule)
                matrix = self.fields.assemble(blocks={("u", "u"): blocks})
            if wall is not None:
                gap = (mesh.points + trial) @ normal - offset
                contact = areas * penalty * np.maximum(0, gap)
                residual[self.indices] += contact[:, None] * normal
                if tangent:
                    nodes = self.indices[(gap > 0) & (areas > 0)]
                    if len(nodes):
                        weights = areas[(gap > 0) & (areas > 0)] * penalty
                        matrix = matrix + SparseMatrix.from_coo(size=force.size, rows=np.repeat(nodes, 3, axis=1).ravel(), columns=np.tile(nodes, (1, 3)).ravel(), values=(weights[:, None, None] * np.outer(normal, normal)).ravel())
            return residual, matrix, stress / len(rule)

        values, residual, stress = _equilibrium_path(evaluate=evaluate, force=vector, fixed=self.fixed, steps=steps, iterations=iterations, rtol=self.rtol, continuation=continuation, history=history, solver=linear_solver, partitions=partitions, stability=stability)
        displacement = values[self.indices]
        deviator = stress - np.trace(stress, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
        return ElasticResult(displacement, stress, np.sqrt(1.5 * np.sum(deviator**2, axis=(1, 2))), residual[self.indices])


def _equilibrium_path(*, evaluate, force, fixed, steps, iterations, rtol, continuation, history, solver="direct", partitions=None, stability=False):
    """Trace equilibria in displacement and dead-load fraction. Return only full load."""
    free = np.setdiff1d(np.arange(force.size), fixed)
    reference = np.linalg.norm(force[free])
    base = np.zeros_like(force)
    fraction = 0.0
    nominal = 1 / steps
    increment = nominal
    direction = None
    scale = None
    arc = continuation == "arc"
    retries = 0
    finish = None
    # The first equilibrium defines the displacement scale per unit load.
    # In scaled (u, lambda) space the secant defines a normal plane.
    for attempt in range(4 * steps + 32):
        tracing = arc and direction is not None and finish is None
        if tracing:
            predicted = base + increment * direction[:-1]
            target = fraction + increment * direction[-1]
        else:
            target = 1.0 if not reference else min(1.0, fraction + increment)
            if finish is not None or 1 - target < 1e-14:
                target = 1.0
            predicted = base
            if finish is not None:
                predicted = finish
            elif direction is not None and direction[-1] > 0:
                predicted = base + (target - fraction) * direction[:-1] / direction[-1]
        trial = predicted
        factor = target
        record = dict(
            method="arc" if tracing else "load",
            start=fraction,
            load=float(target),
            residuals=[],
            damping=[],
            accepted=False,
        )
        if history is not None:
            history.append(record)
        norms = record["residuals"]
        for iteration in range(2 * iterations + 1):
            state = evaluate(trial, factor, True)
            if state is None:
                if iteration == 0 and not tracing and predicted is not base:
                    trial = base
                    continue
                break
            residual, matrix, stress = state
            norm = np.linalg.norm(residual[free])
            if not np.isfinite(norm):
                break
            norms.append(float(norm / reference if reference else norm))
            record["load"] = float(factor)
            if norm <= rtol * reference:
                if stability:
                    record["lowestStiffness"] = _lowest_stiffness(matrix, free)
                if trial.size % 3 == 0:
                    record["peakMeters"] = float(np.linalg.norm(trial.reshape(3, -1), axis=0).max())
                record["accepted"] = True
                break
            if iteration >= iterations:
                # Extend only for sustained progress. A stalled solve needs a smaller step.
                if iteration == 2 * iterations or len(norms) < 2 or norms[-1] >= 0.95 * norms[max(0, len(norms) - 6)]:
                    break
            if tracing:
                # Bordered Newton system remains usable at a simple fold where K is singular.
                # The last row holds the correction on the predictor's normal plane.
                values, columns, offsets = matrix._operator.csr()
                n = force.size
                rows = np.repeat(np.arange(n), np.diff(offsets))
                normal = np.r_[direction[:-1] / scale**2, direction[-1]] * reference
                matrix = SparseMatrix.from_coo(
                    size=n + 1,
                    rows=np.r_[rows, np.arange(n), np.full(n + 1, n)],
                    columns=np.r_[columns, np.full(n, n), np.arange(n + 1)],
                    values=np.r_[values, -force, normal],
                )
            rhs = np.r_[-residual, 0.0] if tracing else -residual
            update = _newton_update(matrix, rhs, fixed, solver, partitions, record)
            correction, change = (update[:-1], update[-1]) if tracing else (update, 0.0)
            for damping in 0.5 ** np.arange(16):
                candidate = trial + damping * correction
                load = factor + damping * change
                check = evaluate(candidate, load, False)
                if check is not None and np.linalg.norm(check[0][free]) < norm:
                    trial, factor = candidate, load
                    record["damping"].append(float(damping))
                    break
            else:
                break
        if not record["accepted"]:
            retries += 1
            if retries > 8:
                break
            increment *= 0.5
            if continuation == "auto" and direction is not None:
                arc = True
            finish = None
            continue
        if factor == 1.0 or not reference:
            return trial, residual, stress
        if factor > 1:
            # Interpolate back to the requested load, then enforce equilibrium there.
            finish = base + (trial - base) * ((1 - fraction) / (factor - fraction))
            continue
        delta = trial - base
        if scale is None:
            scale = np.linalg.norm(delta) / factor
            if not scale:
                break
        length = np.hypot(np.linalg.norm(delta) / scale, factor - fraction)
        if not length:
            break
        direction = np.r_[delta, factor - fraction] / length
        base, fraction = trial, float(factor)
        retries = 0
        if len(norms) <= 6:
            increment = min(nominal, increment * 1.5)
        elif len(norms) > max(8, iterations // 2):
            increment = max(nominal / 256, increment * 0.5)
    last = f"{norms[-1]:.3g}" if norms else "invalid deformation"
    error = ConvergenceError(f"Finite strain Newton iteration did not converge. Last equilibrium {fraction:.3%} load, last relative residual {last}.")
    error.history = history
    raise error


def _shape_gradients(linear, barycentric):
    """Physical P2 gradients on straight tetrahedra in FunctionSpace edge order."""
    left, right = np.array([[0, 1, 2, 0, 1, 2], [1, 2, 0, 3, 3, 3]])
    vertex = (4 * barycentric - 1)[:, None] * linear
    edge = 4 * (barycentric[left, None] * linear[:, right] + barycentric[right, None] * linear[:, left])
    return np.concatenate((vertex, edge), axis=1)


def _material_state(displacement, gradients, mu, lam):
    """Deformation, inverse transpose, volume ratio and first Piola stress."""
    deformation = np.eye(3) + np.einsum("tni,tnj->tij", displacement, gradients)
    ratio = np.linalg.det(deformation)[:, None, None]
    if not np.all(np.isfinite(ratio) & (ratio > 0)):
        return None
    inverse = np.linalg.inv(deformation).transpose(0, 2, 1)
    coefficient = mu - lam * np.log(ratio)
    stress = mu * deformation - coefficient * inverse
    return deformation, inverse, ratio, coefficient, stress


def _traction_jumps(solid, displacement):
    """Squared reference-traction jumps at shared face centroids, weighted by face area and diameter."""
    cells = solid.space.cells
    count = len(cells)
    faces = np.concatenate([np.delete(cells[:, :4], i, axis=1) for i in range(4)])
    faces.sort(axis=1)
    order = np.lexsort(faces.T)
    shared = np.flatnonzero(np.all(faces[order[:-1]] == faces[order[1:]], axis=1))
    first, second = order[shared], order[shared + 1]
    vertices = solid.space.points[faces[first]]
    a, b = vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]
    normals = np.cross(a, b)
    twice_area = np.linalg.norm(normals, axis=1)
    diameter = np.maximum.reduce([np.linalg.norm(edge, axis=1) for edge in (a, b, a - b)])
    local = displacement[cells]
    stresses = []
    for face in range(4 if solid.space.order == 2 else 1):
        gradients = solid.gradients
        if solid.space.order == 2:
            gradients = _shape_gradients(gradients, (1 - np.eye(4)[face]) / 3)
        state = _material_state(local, gradients, solid.mu[:, None, None], solid.lam[:, None, None])
        if state is None:
            raise ValueError("Invalid deformation at a face centroid")
        stresses.append(state[-1])
    stress = np.concatenate(stresses)
    difference = stress[first % len(stress)] - stress[second % len(stress)]
    jump = np.linalg.norm(np.einsum("tij,tj->ti", difference, normals), axis=1) / twice_area
    jump[jump < 1e-10 * np.max(np.abs(stress))] = 0
    weight = 0.25 * diameter * twice_area * jump**2
    return sum(np.bincount(side % count, weights=weight, minlength=count) for side in (first, second))


def _lowest_stiffness(matrix, free):
    """Lowest algebraic eigenvalue of the constrained displacement tangent in N/m."""
    from scipy.sparse.linalg import LinearOperator, eigsh, splu

    tangent = matrix.to_scipy()[free, :][:, free].tocsc()
    if len(free) <= 128:
        return float(np.linalg.eigvalsh(tangent.toarray())[0])
    # Equal permutations with positive pivots certify positive inertia for the
    # symmetric tangent. Only in that case is nearest zero also leftmost.
    guess = np.random.default_rng(42).standard_normal(len(free))
    try:
        lu = splu(tangent, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0, options={"SymmetricMode": True, "Equil": False})
    except RuntimeError:
        lu = None
    if lu is not None and np.array_equal(lu.perm_r, lu.perm_c):
        negative = np.count_nonzero(lu.U.diagonal() < 0)
        inverse = LinearOperator(tangent.shape, matvec=lu.solve, dtype=float)
        # For a few negative modes recover the entire negative spectrum
        # near zero before trusting its leftmost value. Otherwise use SA.
        for count in (1, 4, 12):
            if count < negative:
                continue
            values = eigsh(tangent, k=count, sigma=0, OPinv=inverse, v0=guess, tol=1e-8, return_eigenvectors=False)
            if np.count_nonzero(values < 0) == negative:
                return float(values.min())
    values = eigsh(tangent, k=1, which="SA", v0=guess, tol=1e-8, return_eigenvectors=False)
    return float(values[0])


def _newton_update(matrix, rhs, fixed, solver, partitions, record):
    """Solve a constrained tangent or bordered correction with a true residual check."""
    if solver == "direct":
        return ConstrainedSystem(matrix=matrix, dofs=fixed).solve(rhs=rhs).values
    from scipy.sparse.linalg import LinearOperator, gmres, splu

    free = np.setdiff1d(np.arange(len(rhs)), fixed)
    operator = matrix.to_scipy()[free, :][:, free].tocsr()
    # Restrict one-ring overlapping Schwarz corrections to disjoint interiors.
    # Keep the dense continuation border out of the adjacency graph.
    partitions, prolong = partitions
    bordered = len(rhs) > partitions.size
    n = len(free) - int(bordered)
    labels = partitions[free[:n]]
    stiffness = operator[:n, :n]
    if prolong is not None:
        restrict = prolong.T.tocsr()
        coarse = splu((restrict @ stiffness @ prolong).tocsc(), permc_spec="MMD_AT_PLUS_A")
    blocks = []
    for label in np.unique(labels):
        interior = np.flatnonzero(labels == label)
        region = np.union1d(interior, stiffness[interior].indices)
        block = stiffness[region, :][:, region].tocsc()
        blocks.append((interior, region, np.searchsorted(region, interior), splu(block, permc_spec="MMD_AT_PLUS_A")))

    def apply_blocks(load):
        result = np.empty(n)
        for interior, region, local, lu in blocks:
            result[interior] = lu.solve(load[region])[local]
        if prolong is not None:
            result += prolong @ coarse.solve(restrict @ (load - stiffness @ result))
        return result

    if bordered:
        column = apply_blocks(operator[:n, n].toarray().ravel())
        row = operator[n, :n].toarray().ravel()
        schur = operator[n, n] - row @ column
        if not np.isfinite(schur) or schur == 0:
            raise ConvergenceError("Singular arc-length preconditioner")

    def precondition(load):
        values = apply_blocks(load[:n])
        if not bordered:
            return values
        extra = (load[n] - row @ values) / schur
        return np.r_[values - extra * column, extra]

    preconditioner = LinearOperator(operator.shape, matvec=precondition, dtype=float)
    iterations = []
    # Right preconditioning keeps the Krylov stopping test in force units.
    # The outer Newton loop independently checks the nonlinear equilibrium.
    system = LinearOperator(operator.shape, matvec=lambda x: operator @ (preconditioner @ x), dtype=float)
    auxiliary, info = gmres(system, rhs[free], rtol=1e-8, atol=0, restart=80, maxiter=15, callback=iterations.append, callback_type="pr_norm")
    solution = preconditioner @ auxiliary
    relative = np.linalg.norm(operator @ solution - rhs[free]) / np.linalg.norm(rhs[free])
    record.setdefault("linearIterations", []).append(len(iterations))
    if info or not np.isfinite(relative) or relative > 1e-8:
        raise ConvergenceError(f"Schwarz GMRES failed at relative residual {relative:.3g}")
    result = np.zeros_like(rhs)
    result[free] = solution
    return result
