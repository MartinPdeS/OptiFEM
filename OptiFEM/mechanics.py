"""Small-strain isotropic mechanics on linear tetrahedra, in SI units."""

from dataclasses import dataclass
import numpy as np
from .forms import AffineElements
from .mixed import MixedSpace, ConstrainedSystem
from .space import FunctionSpace, _real


@dataclass(frozen=True)
class ElasticResult:
    """Nodal displacement (N,3) in m, stress (T,3,3) and von Mises (T,) in Pa, nodal residual forces (N,3) in N."""

    displacement: np.ndarray
    stress: np.ndarray
    von_mises: np.ndarray
    reactions: np.ndarray


class ElasticSolid:
    """Factor a clamped, isotropic solid for repeated static or modal studies.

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
    """

    def __init__(self, *, space: FunctionSpace, young, poisson, clamp: str):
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
        local = np.einsum("tpij,tij->tp", self.strain, self._stress(strain=free)) * mesh.measures[:, None]
        rhs = self.fields.assemble_load(blocks={"u": local})
        for face, traction in (tractions or {}).items():
            facets = mesh.face_indices(name=face)
            if not len(facets) or np.shape(traction) != (3,) or not np.all(np.isfinite(traction)):
                raise ValueError("Expected a surface and a finite traction vector")
            np.add.at(rhs, self.indices[mesh.boundary_facets[facets]], mesh.boundary_measures[facets, None, None] * np.asarray(traction) / 3)
        result = self.system.solve(rhs=rhs)
        displacement = result.values[self.indices]
        strain = np.einsum("tpij,tp->tij", self.strain, displacement[mesh.cells].transpose(0, 2, 1).reshape(len(mesh.cells), 12))
        stress = self._stress(strain=strain - free)
        deviator = stress - np.trace(stress, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
        return ElasticResult(displacement, stress, np.sqrt(1.5 * np.sum(deviator**2, axis=(1, 2))), result.residual[self.indices])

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
