"""Nonlinear thermal balance and low-Reynolds-number flow."""

from dataclasses import dataclass
import numpy as np
from .space import SparseMatrix
from .core.arrays import _real
from .forms import AffineElements
from .mixed import MixedSpace, ConstrainedSystem
from .evolution import PDEProblem


class EnthalpyHeat:
    """Lumped enthalpy, radiation and contact on linear simplices.

    Parameters
    ----------
    mesh : FunctionSpace
        Linear triangular or tetrahedral thermal mesh in metres.
    conductivity : array_like
        Conductivity in W/(m K), scalar or cellwise.
    capacity : float
        Volumetric heat capacity at reference in J/(m³ K).
    slope : float
        Fractional heat capacity slope in inverse kelvin.
    reference : float
        Reference and radiation environment temperature in kelvin.
    latent : float
        Volumetric latent heat in J/m³.
    melting, width : float
        Melting point and smooth phase interval scale in K.
    emissivity : array_like
        Scalar or one value per exterior facet, between zero and one.
    links : sequence
        Triples (node, node, conductance) representing thermal contact
        between disjoint meshes with duplicated interface nodes. Supply
        area times interface conductance in W/K, per metre in 2D.
    """

    def __init__(self, *, mesh, conductivity, capacity, slope=0.0, reference=293.15, latent=0.0, melting=273.15, width=1.0, emissivity=0.0, links=()):
        if mesh.order != 1 or not np.isfinite([capacity, slope, reference, latent, melting, width]).all() or min(capacity, reference, melting, width) <= 0 or latent < 0 or np.any(_real(values=conductivity, name="conductivity") <= 0):
            raise ValueError("Check positive thermal properties and use P1 cells")
        eps = _real(values=emissivity, name="emissivity")
        if np.any((eps < 0) | (eps > 1)):
            raise ValueError("Check emissivity")
        self.mesh = mesh
        self.capacity = capacity
        self.slope = slope
        self.reference = reference
        self.latent = latent
        self.melting = melting
        self.width = width
        self.radiation = 5.670374419e-8 * mesh.integral_weights(boundary=True, coefficient=eps)
        self.volume = mesh.integral_weights()
        self.stiffness = mesh.stiffness(coefficient=conductivity)
        self.nodes = np.arange(len(mesh.points))
        if len(links):
            ends = _real(values=links, name="links")
            if ends.ndim != 2 or ends.shape[1] != 3 or np.any(ends[:, :2] % 1) or np.any(ends[:, :2] < 0) or np.any(ends[:, :2] >= len(self.nodes)) or np.any(ends[:, 0] == ends[:, 1]) or np.any(ends[:, 2] <= 0):
                raise ValueError("Supply distinct contact nodes and positive conductance")
            i, j = ends[:, :2].astype(int).T
            g = ends[:, 2]
            self.stiffness = self.stiffness + SparseMatrix.from_coo(size=len(self.nodes), rows=np.r_[i, i, j, j], columns=np.r_[i, j, i, j], values=np.r_[g, -g, -g, g])

    def enthalpy(self, *, temperature):
        """Return volumetric enthalpy (J/m³) up to a common additive constant."""
        T = _real(values=temperature, name="temperature")
        d = T - self.reference
        return self.capacity * (d + 0.5 * self.slope * d * d) + 0.5 * self.latent * (1 + np.tanh((T - self.melting) / self.width))

    def solve(self, *, initial, source=0, step=None, fixed=(), temperature=293.15, velocity=None):
        """Compute equilibrium or advance one backward Euler step.

        Parameters
        ----------
        initial : array_like
            Previous or starting temperature (K).
        source : array_like
            Volumetric heating in W/m³ per cell.
        step : float, optional
            Time step in seconds. Omit for equilibrium.
        fixed, temperature : array_like
            Prescribed node indices and kelvin values.
        velocity : array_like, optional
            Cell velocity (T, d) in m/s for constant-capacity advection.

        Returns
        -------
        PDEState
            Nodal kelvin values and residuals.
        """
        T = np.broadcast_to(_real(values=initial, name="initial"), self.nodes.shape)
        if np.min(T) <= 0 or np.any(_real(values=temperature, name="temperature") <= 0) or (step is not None and not 0 < step < np.inf):
            raise ValueError("Use positive absolute temperatures and step")
        matrix = self.stiffness
        if velocity is not None:
            if self.latent or self.slope:
                raise ValueError("Advection requires constant heat capacity")
            matrix = matrix + AffineElements(space=self.mesh).advection(velocity=velocity) * self.capacity
        before = self.enthalpy(temperature=T)

        def nonlinear(*, values, time):
            """Balance stored heat and outgoing net radiation."""
            loss = self.radiation * (values**4 - self.reference**4)
            if step is not None:
                loss += self.volume * (self.enthalpy(temperature=values) - before) / step
            return loss

        def jacobian(*, values, time):
            """Differentiate the same nodal enthalpy as the residual."""
            diagonal = 4 * self.radiation * values**3
            if step is not None:
                fraction = np.tanh((values - self.melting) / self.width)
                capacity = self.capacity * (1 + self.slope * (values - self.reference)) + 0.5 * self.latent * (1 - fraction**2) / self.width
                if np.any(capacity <= 0):
                    raise ValueError("Nonpositive capacity outside the material range")
                diagonal += self.volume * capacity / step
            return SparseMatrix.from_coo(size=len(values), rows=self.nodes, columns=self.nodes, values=diagonal)

        state = PDEProblem(operator=matrix, load=self.mesh.integral_weights(coefficient=source), nonlinear=nonlinear, jacobian=jacobian, dofs=np.asarray(fixed, dtype=int), values=temperature, rtol=1e-10).solve(initial=T)
        if np.min(state.values) <= 0 or np.any(1 + self.slope * (state.values - self.reference) <= 0):
            raise ValueError("Temperature outside physical range")
        return state


@dataclass(frozen=True)
class FlowResult:
    """Nodal velocity (m/s), gauge pressure (Pa), cell divergence (1/s) and relative updates."""

    velocity: np.ndarray
    pressure: np.ndarray
    divergence: np.ndarray
    history: tuple


def laminar_flow(*, mesh, viscosity, density, boundary_velocity, outlet=None, previous=None, dt=None, force=0, temperature=None, expansion=0, gravity=None, reference=293.15, relaxation=0.8, tolerance=1e-8, iterations=100, streamline=False):
    """Solve steady or backward Euler incompressible flow with linear pressure stabilization.

    Parameters
    ----------
    mesh : FunctionSpace
        Connected P1 triangle or tetrahedron domain.
    viscosity, density : float
        Dynamic viscosity (Pa s) and mass density (kg/m³).
    boundary_velocity : array_like
        Prescribed velocity in m/s on all exterior nodes, in sorted
        node order. Net imposed boundary flux must vanish for closed domains.
    outlet : str, optional
        Plane name for zero normal viscous traction minus pressure.
        Velocity data on its interior are ignored. Rim nodes stay fixed.
    previous : array_like, optional
        Previous velocity (nodes, dimension) in m/s for a transient step.
    dt : float, optional
        Backward Euler step in seconds, required with previous.
    force : array_like
        Volumetric force (N/m³), broadcast to (cells, dimension).
    temperature : array_like, optional
        Nodal temperature (K) for Boussinesq buoyancy.
    expansion, gravity, reference : float or array_like
        Volumetric expansion in 1/K, acceleration vector in m/s²
        and reference temperature (K).
    relaxation, tolerance, iterations : float or int
        Velocity relaxation, relative tolerance and Picard step budget.
    streamline : bool
        Add residual-based streamline upwind stabilization to momentum.
        Uses element-mean convection and includes pressure, loads and inertia.
        This is a laminar discretization, not a turbulence closure.

    Returns
    -------
    FlowResult
        Pressure pinned at node zero for closed domains. Use low cell Reynolds numbers.
        The pressure stabilization includes the convective residual.
    """
    if not (0 < viscosity < np.inf and 0 < density < np.inf and 0 < relaxation <= 1 and 0 < tolerance < 1 and type(iterations) is int and iterations > 0):
        raise ValueError("Check fluid properties and iteration controls")
    forms = AffineElements(space=mesh)
    dim = forms.dimension
    mixed = MixedSpace(space=mesh, fields={"v": dim, "p": 1})
    v, p = mixed.dofs(field="v"), mixed.dofs(field="p").ravel()
    boundary = np.unique(mesh.boundary_facets)
    prescribed = np.broadcast_to(_real(values=boundary_velocity, name="boundary velocity"), (len(boundary), dim))
    if outlet is not None:
        facets = mesh.boundary_facets
        free = np.zeros(len(facets), bool)
        free[mesh.face_indices(name=outlet)] = True
        rim = np.unique(facets[~free])
        if len(rim) == len(boundary) or not len(rim):
            raise ValueError("Provide an outlet with interior velocity nodes")
        prescribed = prescribed[np.isin(boundary, rim)]
        boundary = rim
    dofs = v[boundary].ravel() if outlet is not None else np.r_[v[boundary].ravel(), p[0]]
    fixed = prescribed.ravel() if outlet is not None else np.r_[prescribed.ravel(), 0.0]
    velocity = np.zeros_like(mesh.points)
    if (previous is None) != (dt is None):
        raise ValueError("Provide both previous velocity and dt")
    if previous is not None:
        previous = _real(values=previous, name="previous velocity")
        if previous.shape != velocity.shape or not 0 < dt < np.inf:
            raise ValueError("Check previous velocity shape and positive time step")
        velocity[:] = previous
    velocity[boundary] = prescribed
    volume = mesh.measures
    if outlet is None and abs(volume @ forms.divergence(values=velocity)) > 1e-9 * max(volume.sum() ** (1 - 1 / dim) * np.max(abs(velocity)), 1e-30):
        raise ValueError("Balance prescribed inflow and outflow")
    body = np.broadcast_to(_real(values=force, name="force"), (len(volume), dim)).copy()
    if temperature is not None:
        T = _real(values=temperature, name="temperature")
        g = _real(values=gravity, name="gravity")
        if T.shape != (len(velocity),) or g.shape != (dim,) or np.min(T) <= 0 or not np.isfinite([expansion, reference]).all():
            raise ValueError("Check buoyancy inputs")
        body -= density * expansion * (T[mesh.cells].mean(1) - reference)[:, None] * g
    gradients = forms.gradients
    width = dim + 1
    stiffness = gradients @ gradients.transpose(0, 2, 1)
    tau = (volume ** (2 / dim) / (6 * viscosity))[:, None, None]
    weights = volume[:, None, None]
    divergence = np.broadcast_to(gradients.transpose(0, 2, 1).reshape(len(volume), 1, -1), (len(volume), width, dim * width)) * weights / width
    inertia = 0 if dt is None else density / dt
    mass = weights * (np.eye(width) + 1) * (inertia / (width * (width + 1)))
    if previous is not None:
        body += inertia * previous[mesh.cells].mean(axis=1)
    pressure_load = (gradients @ body[:, :, None]) * tau * weights
    rhs = mixed.load(sources={"v": body}) + mixed.assemble_load(blocks={"p": pressure_load[:, :, 0]})
    if previous is not None:
        # Correct the cell-mean inertial load to consistent P1 mass.
        correction = mass @ previous[mesh.cells] - weights * inertia * previous[mesh.cells].mean(axis=1)[:, None, :] / width
        np.add.at(rhs, v[mesh.cells], correction)
    # All scalar components share the same nodal adjacency. Collapse
    # element duplicates once, before forming the mixed block matrix.
    n_nodes = len(velocity)
    keys = mesh.cells[:, :, None].astype(np.int64) * n_nodes + mesh.cells[:, None, :]
    unique, scatter = np.unique(keys.ravel(), return_inverse=True)
    row, column = np.divmod(unique, n_nodes)
    del keys, unique

    def accumulate(local):
        """Sum scalar element blocks in the shared adjacency ordering."""
        return np.bincount(scatter, weights=local.ravel())

    # Unknowns are component-major, followed by pressure. The momentum
    # block is block diagonal, so only one scalar copy needs assembling.
    rows = np.concatenate([row + k * n_nodes for k in range(dim)] * 2 + [row + dim * n_nodes] * (dim + 1))
    columns = np.concatenate([column + k * n_nodes for k in range(dim)] + [column + dim * n_nodes] * dim + [column + k * n_nodes for k in range(dim + 1)])
    divergence = divergence.reshape(len(volume), width, dim, width)
    pressure_gradient = [accumulate(-divergence[:, :, k, :].transpose(0, 2, 1)) for k in range(dim)]
    pressure_stabilization = accumulate(weights * tau * stiffness)
    base = mass + weights * viscosity * stiffness
    history = []
    for _ in range(iterations):
        advection = density * np.einsum("ti,tji->tj", velocity[mesh.cells].mean(1), gradients)
        local_momentum = base + weights * advection[:, None, :] / width
        load = rhs
        coupling = pressure_gradient
        if streamline:
            # SUPG test perturbation times the complete P1 momentum residual.
            # The element-interior viscous Laplacian vanishes for affine fields.
            inverse_time = np.sqrt((1 / tau[:, 0, 0]) ** 2 + np.sum(abs(advection), axis=1) ** 2 + (2 * inertia) ** 2)
            test = volume[:, None] * advection / inverse_time[:, None]
            local_momentum += test[:, :, None] * (advection[:, None, :] + inertia / width)
            coupling = [pressure_gradient[k] + accumulate(test[:, :, None] * gradients[:, None, :, k]) for k in range(dim)]
            load = rhs.copy()
            np.add.at(load, v[mesh.cells], test[:, :, None] * body[:, None, :])
        momentum = accumulate(local_momentum)
        continuity = [accumulate(divergence[:, :, k, :] + (weights * tau * gradients[:, :, k, None]) * (advection[:, None, :] + inertia / width)) for k in range(dim)]
        entries = np.concatenate([momentum] * dim + coupling + continuity + [pressure_stabilization])
        matrix = SparseMatrix.from_coo(size=mixed.size, rows=rows, columns=columns, values=entries)
        solved = ConstrainedSystem(matrix=matrix, dofs=dofs, values=fixed).solve(rhs=load).values
        update = solved[v] - velocity
        history.append(float(np.linalg.norm(update) / max(np.linalg.norm(solved[v]), np.linalg.norm(velocity), 1e-24)))
        if history[-1] < tolerance:
            return FlowResult(solved[v], solved[p], forms.divergence(values=solved[v]), tuple(history))
        velocity += relaxation * update
    raise RuntimeError("Laminar flow iteration failed to converge")
