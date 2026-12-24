"""Small-strain isotropic mechanics on linear tetrahedra, in SI units."""

from dataclasses import dataclass
import numpy as np
from .forms import AffineElements
from .mixed import MixedSpace, ConstrainedSystem
from .space import FunctionSpace, _real, _workers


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
    workers : int
        Native threads for matrix-free element products.
    rtol : float
        Relative free-force residual tolerance for CG.
    """

    def __init__(self, *, space: FunctionSpace, young, poisson, clamp: str, method: str = "direct", workers: int = 1, rtol: float = 1e-9):
        if space.cells.shape[1] != 4 or space.points.shape[1] != 3:
            raise ValueError("Expected linear tetrahedra")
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
        gradients = AffineElements(space=space).gradients
        if method not in ("direct", "cg") or not 0 < rtol < 1:
            raise ValueError("Choose direct or cg and a tolerance in (0,1)")
        self.workers = _workers(workers=workers)
        self.rtol = rtol
        self.iterations = 0
        self.method = method
        self.gradients = np.ascontiguousarray(gradients)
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

    def solve(self, *, temperature_change=0.0, expansion=0.0, tractions=None, imposed_strain=None) -> ElasticResult:
        """Solve static equilibrium with thermal strain and surface loading.

        Parameters
        ----------
        temperature_change, expansion : array_like
            Change from stress-free temperature (K) and expansion (1/K), scalar or per cell.
        tractions : dict, optional
            Exterior plane names mapped to constant three-component tractions in Pa.
        imposed_strain : array_like, optional
            Additional symmetric stress-free strain (3,3) or (T,3,3).

        Returns
        -------
        ElasticResult
            SI fields on the original mesh.
        """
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
        for face, traction in (tractions or {}).items():
            facets = mesh.face_indices(name=face)
            if not len(facets) or np.shape(traction) != (3,) or not np.all(np.isfinite(traction)):
                raise ValueError("Expected a surface and a finite traction vector")
            np.add.at(rhs, self.indices[mesh.boundary_facets[facets]], mesh.boundary_measures[facets, None, None] * np.asarray(traction) / 3)
        if self.method == "direct":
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
                    raise RuntimeError("Elastic CG did not converge")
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
        raise RuntimeError("Mechanical modes did not converge")
