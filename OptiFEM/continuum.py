"""Nonlinear thermal balance and low-Reynolds-number flow."""

from dataclasses import dataclass
import numpy as np
from .space import SparseMatrix
from .core.arrays import _magnitude, _real
from .forms import AffineElements
from .mixed import MixedSpace, ConstrainedSystem
from .evolution import PDEProblem
from ._native import ConvergenceError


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
        conductivity = _magnitude(conductivity, "W/(m*K)")
        capacity = _magnitude(capacity, "J/(m**3*K)")
        slope = _magnitude(slope, "1/K")
        reference = _magnitude(reference, "K")
        latent = _magnitude(latent, "J/m**3")
        melting = _magnitude(melting, "K")
        width = _magnitude(width, "K", difference=True)
        emissivity = _magnitude(emissivity, "dimensionless")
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
            unit = "W/K" if mesh.points.shape[1] == 3 else "W/(m*K)"
            links = [(i, j, _magnitude(g, unit)) for i, j, g in links]
            ends = _real(values=links, name="links")
            if ends.ndim != 2 or ends.shape[1] != 3 or np.any(ends[:, :2] % 1) or np.any(ends[:, :2] < 0) or np.any(ends[:, :2] >= len(self.nodes)) or np.any(ends[:, 0] == ends[:, 1]) or np.any(ends[:, 2] <= 0):
                raise ValueError("Supply distinct contact nodes and positive conductance")
            i, j = ends[:, :2].astype(int).T
            g = ends[:, 2]
            self.stiffness = self.stiffness + SparseMatrix.from_coo(size=len(self.nodes), rows=np.r_[i, i, j, j], columns=np.r_[i, j, i, j], values=np.r_[g, -g, -g, g])

    def enthalpy(self, *, temperature):
        """Return volumetric enthalpy (J/m³) up to a common additive constant."""
        temperature = _magnitude(temperature, "K")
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
        initial = _magnitude(initial, "K")
        source = _magnitude(source, "W/m**3")
        step = _magnitude(step, "s")
        temperature = _magnitude(temperature, "K")
        velocity = _magnitude(velocity, "m/s")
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
    effective_viscosity: np.ndarray | None = None
    reactions: np.ndarray | None = None


@dataclass(frozen=True, kw_only=True)
class FlowClosure:
    """Generalized Newtonian and algebraic eddy viscosity in SI units.

    Parameters
    ----------
    model : str
        newtonian, carreau, mixing_length (algebraic RANS), smagorinsky or wale (3D LES).
    scale : float
        Carreau relaxation time (s), mixing length (m), or dimensionless LES constant.
    exponent : float
        Carreau power index in (0, 1].
    eddy : array_like, optional
        Cellwise kinematic eddy viscosity (m²/s) for the frozen SST update.
    plateau : float
        High-shear dynamic viscosity (Pa s). The solver viscosity is the zero-shear value.
    """

    model: str
    scale: float = 0.0
    exponent: float = 0.5
    plateau: float = 0.0
    eddy: object = None

    def viscosity(self, *, strain, molecular, density, width, gradient=None):
        """Return dynamic viscosity in Pa s for equivalent strain rates in inverse seconds."""
        if self.model == "sst":
            eddy = _real(values=self.eddy, name="eddy viscosity")
            if eddy.shape != strain.shape or np.any(eddy < 0):
                raise ValueError("Check SST cell viscosities.")
            return molecular + density * eddy
        if self.model == "newtonian":
            return np.full_like(strain, molecular, dtype=float)
        if not 0 < self.scale < np.inf:
            raise ValueError("Choose a positive finite closure scale.")
        if self.model == "carreau":
            if not 0 < self.exponent <= 1 or not 0 <= self.plateau <= molecular:
                raise ValueError("Check Carreau exponent and viscosity plateau.")
            return self.plateau + (molecular - self.plateau) * (1 + (self.scale * strain) ** 2) ** ((self.exponent - 1) / 2)
        if self.model == "wale":
            # Nicoud & Ducros (1999), doi:10.1023/A:1009995426001.
            g = _real(values=gradient, name="velocity gradient")
            if g.shape != (*np.shape(strain), 3, 3):
                raise ValueError("WALE requires a 3D velocity gradient per cell.")
            square = g @ g
            deviator = (square + square.swapaxes(-1, -2)) / 2 - np.trace(square, axis1=-2, axis2=-1)[..., None, None] * np.eye(3) / 3
            norm2 = np.sum(deviator**2, axis=(-2, -1))
            denom = (strain**2 / 2) ** 2.5 + norm2**1.25
            frequency = np.divide(norm2**1.5, denom, out=np.zeros_like(norm2), where=denom > 0)
            return molecular + density * (self.scale * width) ** 2 * frequency
        if self.model not in ("mixing_length", "smagorinsky"):
            raise ValueError("Unknown stress closure.")
        length = self.scale * width if self.model == "smagorinsky" else self.scale
        return molecular + density * length**2 * strain


def laminar_flow(
    *, mesh, viscosity, density, boundary_velocity, outlet=None, previous=None, dt=None, force=0, temperature=None, expansion=0, gravity=None, reference=293.15, relaxation=0.8, tolerance=1e-8, iterations=100, streamline=False, closure=None, nodal_force=None, previous_points=None, porous_drag=0
) -> FlowResult:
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
    closure : FlowClosure, optional
        Use symmetric viscous stress and update viscosity inside each Picard iteration.
        Smagorinsky requires transient tetrahedra. No wall damping is assumed.
    porous_drag : array_like, optional
        Nonnegative isotropic Brinkman resistance in Pa s/m² (molecular
        viscosity divided by permeability), scalar or one value per cell.
        Zero gives free flow. The porous matrix is stationary.
    previous_points : array_like, optional
        Previous mesh coordinates (nodes, dimension) in metres, with unchanged
        connectivity. Uses backward Euler ALE with relative convection. Supply
        physical boundary velocities, including no-slip wall motion.
    nodal_force : array_like, optional
        Integrated force in N per node and component (per metre of depth in 2D).

    Returns
    -------
    FlowResult
        Pressure pinned at node zero for closed domains. Use low cell Reynolds numbers.
        The pressure stabilization includes the convective residual.
    """
    viscosity = _magnitude(viscosity, "Pa*s")
    density = _magnitude(density, "kg/m**3")
    boundary_velocity = _magnitude(boundary_velocity, "m/s")
    previous = _magnitude(previous, "m/s")
    dt = _magnitude(dt, "s")
    force = _magnitude(force, "N/m**3")
    temperature = _magnitude(temperature, "K")
    expansion = _magnitude(expansion, "1/K")
    gravity = _magnitude(gravity, "m/s**2")
    reference = _magnitude(reference, "K")
    previous_points = _magnitude(previous_points, "m")
    nodal_force = _magnitude(nodal_force, "N" if mesh.points.shape[1] == 3 else "N/m")
    porous_drag = _magnitude(porous_drag, "Pa*s/m**2")
    if not (0 < viscosity < np.inf and 0 < density < np.inf and 0 < relaxation <= 1 and 0 < tolerance < 1 and type(iterations) is int and iterations > 0):
        raise ValueError("Check fluid properties and iteration controls")
    forms = AffineElements(space=mesh)
    dim = forms.dimension
    if closure is not None and (not isinstance(closure, FlowClosure) or (closure.model in ("smagorinsky", "wale") and (dim != 3 or dt is None))):
        raise ValueError("Choose a flow closure. LES requires transient 3D flow.")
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
    mesh_speed = None
    if previous_points is not None:
        old = _real(values=previous_points, name="previous coordinates")
        if old.shape != mesh.points.shape or dt is None:
            raise ValueError("Provide the preceding mesh coordinates and transient flow state.")
        # The linear trajectory is nonsingular iff the previous-to-current
        # element map has no real nonpositive eigenvalue.
        before = old[mesh.cells]
        after = mesh.points[mesh.cells]
        try:
            mapping = np.linalg.solve(before[:, 1:] - before[:, :1], after[:, 1:] - after[:, :1])
        except np.linalg.LinAlgError as error:
            raise ValueError("Degenerate previous mesh.") from error
        roots = np.linalg.eigvals(mapping)
        if np.any((roots.real <= 0) & (abs(roots.imag) < 1e-10)):
            raise ValueError("Mesh motion folds a cell. Reduce the step.")
        mesh_speed = (mesh.points - old) / dt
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
    drag = np.broadcast_to(_real(values=porous_drag, name="porous_drag"), volume.shape)
    if np.any(drag < 0):
        raise ValueError("Brinkman resistance must be nonnegative")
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
    if nodal_force is not None:
        forces = _real(values=nodal_force, name="nodal forces")
        if forces.shape != mesh.points.shape:
            raise ValueError("Supply a force vector at each node.")
        rhs[v] += forces
    # Add consistent drag only after assembling the previous-step inertial load.
    reaction = inertia
    if np.any(drag):
        reaction = inertia + drag[:, None, None]
        mass = weights * (np.eye(width) + 1) * (reaction / (width * (width + 1)))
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
    effective = None
    if closure is not None:
        rows = np.concatenate([rows] + [row + i * n_nodes for i in range(dim) for j in range(dim)])
        columns = np.concatenate([columns] + [column + j * n_nodes for i in range(dim) for j in range(dim)])
    base = mass + weights * viscosity * stiffness
    history = []
    for _ in range(iterations):
        transport = velocity if mesh_speed is None else velocity - mesh_speed
        advection = density * np.einsum("ti,tji->tj", transport[mesh.cells].mean(1), gradients)
        extra = []
        if closure is not None:
            gradient = forms.gradient(values=velocity)
            strain = np.linalg.norm(gradient + gradient.swapaxes(1, 2), axis=(1, 2)) / np.sqrt(2)
            effective = closure.viscosity(gradient=gradient, strain=strain, molecular=viscosity, density=density, width=volume ** (1 / dim))
            if not np.all(np.isfinite(effective) & (effective > 0)):
                raise ValueError("Invalid effective viscosity.")
            # Keep the stabilization time based on molecular viscosity.
            # Assemble both gradients of the symmetric Cauchy stress.
            dynamic = weights * effective[:, None, None]
            base = mass + dynamic * stiffness
            extra = [accumulate(dynamic * gradients[:, :, j, None] * gradients[:, None, :, i]) for i in range(dim) for j in range(dim)]
        local_momentum = base + weights * advection[:, None, :] / width
        load = rhs
        coupling = pressure_gradient
        if streamline:
            # SUPG test perturbation times the complete P1 momentum residual.
            # The element-interior viscous Laplacian vanishes for affine fields.
            inverse_time = np.sqrt((1 / tau[:, 0, 0]) ** 2 + np.sum(abs(advection), axis=1) ** 2 + (2 * inertia + drag) ** 2)
            test = volume[:, None] * advection / inverse_time[:, None]
            local_momentum += test[:, :, None] * (advection[:, None, :] + reaction / width)
            coupling = [pressure_gradient[k] + accumulate(test[:, :, None] * gradients[:, None, :, k]) for k in range(dim)]
            load = rhs.copy()
            np.add.at(load, v[mesh.cells], test[:, :, None] * body[:, None, :])
        momentum = accumulate(local_momentum)
        continuity = [accumulate(divergence[:, :, k, :] + (weights * tau * gradients[:, :, k, None]) * (advection[:, None, :] + reaction / width)) for k in range(dim)]
        entries = np.concatenate([momentum] * dim + coupling + continuity + [pressure_stabilization] + extra)
        matrix = SparseMatrix.from_coo(size=mixed.size, rows=rows, columns=columns, values=entries)
        solved = ConstrainedSystem(matrix=matrix, dofs=dofs, values=fixed).solve(rhs=load).values
        update = solved[v] - velocity
        history.append(float(np.linalg.norm(update) / max(np.linalg.norm(solved[v]), np.linalg.norm(velocity), 1e-24)))
        if history[-1] < tolerance:
            reactions = (matrix @ solved - load)[v] if closure is not None else None
            return FlowResult(solved[v], solved[p], forms.divergence(values=solved[v]), tuple(history), effective, reactions)
        velocity += relaxation * update
    raise ConvergenceError("Laminar flow iteration failed to converge")
