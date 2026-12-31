"""Steady heat, electrostatic and direct-current fields on a shared FEM mesh."""

from dataclasses import dataclass
from collections.abc import Mapping
import numpy as np
from .backends import select_backend
from .coupling import FieldTransfer
from numpy.typing import ArrayLike
from .evolution import PDEProblem
from .materials import AnisotropicMaterial, Material, material_library
from .space import FunctionSpace, LinearSolver, SparseMatrix
from .core.arrays import _magnitude, _coefficient, _real, _workers

VACUUM_PERMITTIVITY = 8.8541878188e-12


@dataclass(frozen=True, kw_only=True)
class ThermalProperties:
    """Isotropic steady thermal data.

    Parameters
    ----------
    conductivity : float
        Positive thermal conductivity in W/(m K).
    thermo_optic_coefficient : float
        Linear refractive index derivative per K, common to principal axes.
    reference_temperature : float
        Temperature in K at which the optical model applies.
    """

    conductivity: float
    thermo_optic_coefficient: float = 0.0
    reference_temperature: float = 293.15

    def __post_init__(self):
        """Check the SI material data."""
        for key, unit in (("conductivity", "W/(m*K)"), ("thermo_optic_coefficient", "1/K"), ("reference_temperature", "K")):
            object.__setattr__(self, key, _magnitude(getattr(self, key), unit))
        data = _real(values=[self.conductivity, self.thermo_optic_coefficient, self.reference_temperature], name="thermal data")
        if data.shape != (3,) or self.conductivity <= 0 or self.reference_temperature < 0:
            raise ValueError("Invalid thermal material")


@dataclass(frozen=True, kw_only=True)
class ElectricalProperties:
    """Static dielectric, conduction and linear electro-optic data.

    Parameters
    ----------
    relative_permittivity : float, optional
        Positive dimensionless static permittivity.
    conductivity : float, optional
        Positive DC conductivity in S/m.
    pockels : array_like, optional
        Real (3,3,3) tensor in m/V in lab coordinates. Its first two
        indices are symmetric. A (6,3) table uses xx, yy, zz, yz, xz, xy
        without shear factors. The last index contracts with the bias field.
    """

    relative_permittivity: float | None = None
    conductivity: float | None = None
    pockels: ArrayLike | None = None

    def __post_init__(self):
        """Expand contracted coefficients into the Cartesian tensor."""
        for key, unit in (("relative_permittivity", "dimensionless"), ("conductivity", "S/m")):
            value = _magnitude(getattr(self, key), unit)
            object.__setattr__(self, key, value)
            if value is not None and (_real(values=value, name="electrical property").ndim or value <= 0):
                raise ValueError("Expected positive static material data")
        if self.pockels is not None:
            tensor = _real(values=_magnitude(self.pockels, "m/V"), name="pockels").copy()
            if tensor.shape == (6, 3):
                tensor = tensor[np.array([[0, 5, 4], [5, 1, 3], [4, 3, 2]])]
            if tensor.shape != (3, 3, 3) or not np.allclose(tensor, tensor.swapaxes(0, 1), rtol=1e-12, atol=0):
                raise ValueError("Expected a symmetric Pockels tensor in m/V")
            tensor.flags.writeable = False
            object.__setattr__(self, "pockels", tensor)


@dataclass(frozen=True, kw_only=True)
class MultiphysicsMaterial:
    """Optical and optional static properties of one waveguide region.

    Parameters
    ----------
    optical : scalar, str, Material or AnisotropicMaterial
        Refractive index or optical model at the reference temperature.
    thermal : ThermalProperties, optional
        Conductivity and linear index response.
    electrical : ElectricalProperties, optional
        Static material data and optical impermeability response.
    """

    optical: object
    thermal: ThermalProperties | None = None
    electrical: ElectricalProperties | None = None

    def __post_init__(self):
        """Resolve optical data independently of DC parameters."""
        optical = material_library[self.optical] if isinstance(self.optical, str) else self.optical
        if not isinstance(optical, (Material, AnisotropicMaterial)):
            optical = Material(index=optical)
        object.__setattr__(self, "optical", optical)

    def __call__(self, *, wavelength: float):
        """Return the unbiased index or relative tensor at a wavelength in m."""
        return self.optical(wavelength=wavelength)


@dataclass(frozen=True, kw_only=True)
class StaticField:
    """Solution of a steady scalar boundary problem in SI units.

    Attributes
    ----------
    values : ndarray, shape (N,)
        Temperature (K) or potential (V) at mesh nodes.
    cell_values : ndarray, shape (T,)
        Element mean of the solution.
    gradient : ndarray, shape (T,d)
        Physical gradient at each reference barycenter, K/m or V/m.
    reactions : ndarray, shape (N,)
        Applied nodal Dirichlet reactions, positive into the domain.
        Units are W, C or A in 3D and per axial meter in 2D.
    residual : float
        Largest absolute free-node imbalance in reaction units.
    backend, precision : str
        Resolved computing device and numerical precision.
    """

    space: FunctionSpace
    kind: str
    values: np.ndarray
    cell_values: np.ndarray
    gradient: np.ndarray
    coefficient: np.ndarray
    mean_square_gradient: np.ndarray
    reactions: np.ndarray
    residual: float
    backend: str = "cpu"
    precision: str = "float64"

    def check_mesh(self, *, space: FunctionSpace):
        """Reject field transfers between different nodal or element orderings."""
        if self.space is not space and (not np.array_equal(self.space.points, space.points) or not np.array_equal(self.space.cells, space.cells)):
            raise ValueError("Coupling requires matching meshes and cell ordering")

    @property
    def temperature(self):
        """Return nodal temperatures in K."""
        if self.kind != "thermal":
            raise ValueError("Expected a thermal result")
        return self.values

    @property
    def potential(self):
        """Return nodal potentials in V."""
        if self.kind == "thermal":
            raise ValueError("Expected an electrical result")
        return self.values

    @property
    def electric_field(self):
        """Return the negative potential gradient in V/m, shape (T,d)."""
        if self.kind == "thermal":
            raise ValueError("Expected an electrical result")
        return -self.gradient

    @property
    def flux(self):
        """Return heat flux, displacement or current density in W, C or A per m²."""
        return -self.coefficient[:, None] * self.gradient

    @property
    def joule_heating(self):
        """Return cell-averaged DC power density in W/m³, including P2 variation."""
        if self.kind != "current":
            raise ValueError("Joule heating requires a DC conduction solve")
        return self.coefficient * self.mean_square_gradient

    @property
    def dissipated_power(self) -> float:
        """Return total Joule power in W for 3D or W/m for 2D."""
        return float(self.joule_heating @ self.space.measures)

    def plot(self, *, quantity: str = "value", show_edges: bool = False):
        """Return a Plotly map of value, field, flux or joule_heating.

        Cell vector quantities display magnitudes. Three-dimensional maps
        show the exterior facets of the tetrahedral mesh.
        """
        from .plotting import mesh_figure

        if quantity == "value":
            label = "Temperature (K)" if self.kind == "thermal" else "Potential (V)"
            figure = mesh_figure(space=self.space, values=self.values, label=label, colorscale="Viridis", show_edges=show_edges, show_vertices=False)
        else:
            if quantity == "field":
                values, label = np.linalg.norm(self.electric_field, axis=1), "Electric field (V/m)"
            elif quantity == "flux":
                values = np.linalg.norm(self.flux, axis=1)
                label = {"thermal": "Heat flux (W/m²)", "current": "Current (A/m²)", "electrostatic": "Displacement (C/m²)"}[self.kind]
            elif quantity == "joule_heating":
                values, label = self.joule_heating, "Heating (W/m³)"
            else:
                raise ValueError("Choose value, field, flux or joule_heating")
            figure = mesh_figure(space=self.space, show_edges=show_edges, show_vertices=False)
            if self.space.points.shape[1] == 3:
                owners = {tuple(sorted(np.delete(cell[:4], i))): number for number, cell in enumerate(self.space.cells) for i in range(4)}
                values = values[[owners[tuple(sorted(face[:3]))] for face in self.space.boundary_facets]]
            figure.data[0].update(intensity=np.repeat(values, 4 if self.space.order == 2 else 1), intensitymode="cell", colorscale="Viridis")
        figure.data[0].update(showscale=True, colorbar=dict(title=label))
        return figure


class SteadySolver:
    """Shared scalar boundary conditions on exterior facets.

    Select boundaries by x_min, x_max, y_min, y_max, z_min, z_max,
    all, an integer facet vector, or a Boolean facet mask. Unspecified
    boundaries have zero flux. Each connected component needs a fixed
    value or a positive Robin coefficient.
    """

    def __init__(self, *, mesh, coefficient, kind, workers):
        self.space = mesh if isinstance(mesh, FunctionSpace) else mesh.space
        self.names = self.space.region_names if isinstance(mesh, FunctionSpace) else mesh.names
        self.labels = self.space.cell_labels if isinstance(mesh, FunctionSpace) else mesh.labels
        self.kind = kind
        material_unit, self._value_unit, self._source_unit = {
            "thermal": ("W/(m*K)", "K", "W"),
            "current": ("S/m", "V", "A"),
            "electrostatic": ("dimensionless", "V", "C"),
        }[kind]
        self.workers = _workers(workers=workers)
        if coefficient is None:
            if not hasattr(mesh, "models"):
                raise ValueError("Supply material coefficients or a labeled waveguide mesh")
            coefficient = {}
            for name, model in zip(self.names, mesh.models):
                properties = getattr(model, "thermal" if kind == "thermal" else "electrical", None)
                coefficient[name] = getattr(properties, "relative_permittivity" if kind == "electrostatic" else "conductivity", None)
        if isinstance(coefficient, Mapping):
            if any(coefficient.get(self.names[i]) is None for i in np.unique(self.labels)):
                raise ValueError(f"Missing {kind} coefficient on a populated region")
            coefficient = np.asarray([_magnitude(coefficient.get(name), material_unit) if coefficient.get(name) is not None else 0 for name in self.names])[self.labels]
        self.coefficient = _coefficient(values=_magnitude(coefficient, material_unit), count=len(self.space.cells), name=kind).copy()
        if np.any(self.coefficient <= 0):
            raise ValueError("Material coefficients must be positive")
        if kind == "electrostatic":
            self.coefficient *= VACUUM_PERMITTIVITY
        self.source = np.zeros(len(self.space.cells))
        self._fixed = np.zeros(len(self.space.points), dtype=np.int32)
        self._values = np.zeros(len(self.space.points))
        self._inward = np.zeros(len(self.space.boundary_facets))
        self._robin = np.zeros_like(self._inward)
        self._prepared = None
        self._previous = None

    def _facets(self, *, boundary):
        """Validate an exterior facet selector."""
        if isinstance(boundary, str):
            indices = np.arange(len(self._inward)) if boundary == "all" else self.space.face_indices(name=boundary)
        else:
            indices = np.asarray(boundary)
            if indices.dtype.kind == "b" and indices.shape == self._inward.shape:
                indices = np.flatnonzero(indices)
        if indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices) or np.any(indices < 0) or np.any(indices >= len(self._inward)) or len(np.unique(indices)) != len(indices):
            raise ValueError("Expected distinct nonempty boundary facet indices or mask")
        return indices

    def boundary_error(self, *, values, scale=1.0):
        """Measure the largest absolute mismatch at prescribed nodes.

        Parameters
        ----------
        values : array_like
            Solved nodal temperatures (K) or potentials (V), shape (N,).
        scale : float
            Multiplier on prescribed values for a rescaled unit solve.

        Returns
        -------
        float or None
            Maximum error in K or V, or None without prescribed nodes.
        """
        values = np.asarray(values)
        if values.shape != self._values.shape or not np.isfinite(values).all() or not np.isfinite(scale):
            raise ValueError("Expected finite values at all nodes and a finite scale.")
        fixed = self._fixed != 0
        if not fixed.any():
            return None
        return float(np.max(np.abs(values[fixed] - scale * self._values[fixed])))

    def set_dirichlet(self, *, boundary, value):
        """Prescribe K or V as a scalar or vector in sorted boundary node order."""
        self.set_fixed_nodes(nodes=np.unique(self.space.boundary_facets[self._facets(boundary=boundary)]), value=value)

    def set_fixed_nodes(self, *, nodes, value):
        """Prescribe values on mesh nodes, including internal interfaces.

        Parameters
        ----------
        nodes : array_like of int, shape (N,)
            Distinct zero-based indices in the current mesh.
        value : float or array_like of shape (N,)
            Potential in V or temperature in K, in the supplied order.
        """
        nodes = np.asarray(nodes)
        if nodes.ndim != 1 or not len(nodes) or nodes.dtype.kind not in "iu" or nodes.min() < 0 or nodes.max() >= len(self._fixed) or len(np.unique(nodes)) != len(nodes):
            raise ValueError("Select distinct nodes in the current mesh.")
        values = _coefficient(values=_magnitude(value, self._value_unit), name="value", count=len(nodes))
        if np.any((self._fixed[nodes] != 0) & (self._values[nodes] != values)):
            raise ValueError("Conflicting Dirichlet values on shared nodes")
        if self.kind == "thermal" and np.any(values < 0):
            raise ValueError("Temperature must be in kelvin")
        self._fixed[nodes] = 1
        self._values[nodes] = values

    def set_neumann(self, *, boundary, flux):
        """Set inward flux in W/m², C/m² or A/m², scalar or per selected facet."""
        facets = self._facets(boundary=boundary)
        self._inward[facets] = _coefficient(values=_magnitude(flux, self._source_unit + "/m**2"), name="flux", count=len(facets))
        self._robin[facets] = 0

    def set_robin(self, *, boundary, coefficient, ambient):
        """Set outward flux h(u-ambient), with positive h in flux units per K or V."""
        facets = self._facets(boundary=boundary)
        h = _coefficient(values=_magnitude(coefficient, self._source_unit + "/m**2/" + self._value_unit), name="coefficient", count=len(facets))
        reference = _coefficient(values=_magnitude(ambient, self._value_unit), name="ambient", count=len(facets))
        if np.any(h <= 0) or (self.kind == "thermal" and np.any(reference < 0)):
            raise ValueError("Invalid Robin data")
        self._inward[facets] = h * reference
        self._robin[facets] = h

    def add_source(self, *, density, region: str | None = None):
        """Accumulate a scalar or selected-cell density in W/m³, C/m³ or A/m³."""
        mask = np.ones(len(self.source), dtype=bool) if region is None else self.labels == self.names.index(region)
        if not np.any(mask):
            raise ValueError("Empty source region")
        self.source[mask] += _coefficient(values=_magnitude(density, self._source_unit + "/m**3"), count=int(mask.sum()), name="source")

    def solve(self, *, backend: str | None = None, precision: str = "float64", reuse: bool = False, preconditioner: str = "auto", matrix_free: bool = False, previous: StaticField | None = None) -> StaticField:
        """Return steady-state values, gradients and constrained reactions.

        Parameters
        ----------
        backend : str, optional
            Use CG on cpu, auto, metal or cuda. Omit for direct CPU LU.
        precision : str
            float64, mixed, float32 or auto. Auto uses mixed on GPUs and
            retries a failed mixed solve with CPU float64 CG. The returned
            field records the actual backend and precision.
        reuse : bool
            Retain one factorization for repeated loads and warm-start CG
            from the previous field. Reassemble loads and check all matrix
            inputs on every solve. Disable to release the retained state.
        preconditioner : str
            CPU CG accepts jacobi, incomplete_cholesky, amg, schwarz (two-level,
            assembled float64 only) or none. Auto
            selects multigrid for CPU float64 systems with 10000+ nodes.

        matrix_free : bool
            Apply native element products with CPU float64 CG and Jacobi
            scaling instead of forming a global sparse matrix.
        previous : StaticField, optional
            Warm-start CG from the same physics after a local refinement.
            Interpolates linear nodal values and reapplies new constraints.
            All target vertices must be inside the previous domain.

        Returns
        -------
        StaticField
            Nodal solution and reaction diagnostics in SI units.
        """
        selected = "cpu"
        if preconditioner == "schwarz" and (backend != "cpu" or precision != "float64" or matrix_free):
            raise ValueError("Schwarz requires assembled CPU float64 CG")
        if previous is not None:
            if not isinstance(previous, StaticField) or previous.kind != self.kind or (backend is None and not matrix_free):
                raise ValueError("Provide a matching previous field and select a CG backend.")
        if precision == "auto":
            if backend is None or matrix_free:
                precision = "float64"
            else:
                backend = select_backend(backend=backend, precision="mixed" if preconditioner in ("auto", "none", "jacobi") else "float64", size=len(self.space.points), compatible=preconditioner in ("auto", "none", "jacobi"))
                if backend != "cpu":
                    try:
                        return self.solve(backend=backend, precision="mixed", reuse=reuse, preconditioner=preconditioner, previous=previous)
                    except (RuntimeError, FloatingPointError):
                        self._prepared = self._previous = None
                        backend = "cpu"
                precision = "float64"
        if matrix_free:
            if backend not in (None, "cpu") or precision != "float64" or preconditioner not in ("auto", "none", "jacobi"):
                raise ValueError("Matrix-free steady solves require CPU float64 CG with Jacobi or none")
            backend = "cpu"
            if preconditioner == "auto":
                preconditioner = "jacobi"
        if backend is None and precision != "float64":
            raise ValueError("Select a CG backend for reduced precision")

        if backend is None and preconditioner != "auto":
            raise ValueError("Choose a CG backend to set a preconditioner")
        if not reuse:
            self._prepared = self._previous = None
        if backend == "cpu" and precision == "float64" and preconditioner == "auto" and len(self.space.points) >= 10000:
            preconditioner = "amg"

        key = None
        if reuse:
            key = (self.space, backend, precision, preconditioner, self.workers, matrix_free, self.coefficient.tobytes(), self._robin.tobytes(), self._fixed.tobytes())
        cached = reuse and self._prepared is not None and self._prepared[0] == key

        def solve_constrained(operator, rhs):
            """Reuse only when the constrained matrix inputs match exactly."""
            nonlocal selected
            if cached:
                solver = self._prepared[1]
            else:
                if matrix_free:
                    matrix = self.space.matrix_free(diffusion=self.coefficient, boundary=self._robin, workers=self.workers)
                    matrix._fixed = self._fixed.astype(bool)
                    solver = LinearSolver(matrix=matrix, method="cg", preconditioner=preconditioner, rtol=1e-10)
                elif preconditioner == "schwarz":
                    from .schwarz import SchwarzSolver

                    # Bisect the longest axis until each subdomain is small.
                    # Median splits keep stretched and graded meshes balanced.
                    points = self.space.points
                    groups = [np.arange(len(points))]
                    while len(groups[0]) > 512 or len(groups) == 1 and len(points) > 1:
                        children = []
                        for group in groups:
                            coords = points[group]
                            axis = np.argmax(np.ptp(coords, axis=0))
                            mid = (len(group) + 1) // 2
                            order = group[np.argpartition(coords[:, axis], mid - 1)]
                            children.extend((order[:mid], order[mid:]))
                        groups = children
                    labels = np.empty(len(points), dtype=int)
                    for tag, group in enumerate(groups):
                        labels[group] = tag
                    solver = SchwarzSolver(matrix=SparseMatrix(operator=operator), partitions=labels, coarse=True)
                else:
                    matrix = SparseMatrix(operator=operator)
                    solver = matrix.factorize() if backend is None else matrix.factorize(method="cg", backend=backend, precision=precision, preconditioner=preconditioner, workers=self.workers, rtol=1e-5 if precision == "float32" else 1e-12)
                if reuse:
                    self._prepared = (key, solver)
            if backend is None:
                return solver.solve(rhs=rhs)
            selected = "cpu" if preconditioner == "schwarz" else solver.backend
            initial = None
            if previous is not None:
                guess = previous.values if previous.space is self.space else FieldTransfer(source=previous.space, target=self.space).apply(values=previous.values)
                initial = np.where(self._fixed, 0, guess)
            elif reuse and self._previous is not None and self._previous[0] is self.space:
                initial = np.where(self._fixed, 0, self._previous[1])
            if preconditioner == "schwarz":
                values, _ = solver.solve(rhs=rhs, initial=initial, rtol=1e-12)
                return values
            return solver.solve(rhs=rhs, initial=initial)

        values, balance, gradient, average, squared = self.space._space.steady(self.coefficient, self.source, self._inward, self._robin, self._fixed, self._values, self.workers, solve_constrained if backend is not None or reuse else None, matrix_free or cached)
        if reuse and backend is not None:
            self._previous = (self.space, values.copy())
        return StaticField(
            backend=selected,
            precision=precision,
            space=self.space,
            kind=self.kind,
            values=values,
            cell_values=average,
            gradient=gradient,
            coefficient=self.coefficient.copy(),
            mean_square_gradient=squared,
            reactions=np.where(self._fixed, balance, 0.0),
            residual=float(np.max(abs(balance[self._fixed == 0]), initial=0)),
        )


class ThermalSolver(SteadySolver):
    """Steady and transient conduction in 2D or 3D.

    Parameters
    ----------
    mesh : FunctionSpace or WaveguideMesh
        Triangular or tetrahedral domain in meters.
    conductivity : array_like or mapping, optional
        Positive W/(m K), scalar, per cell or by region. Defaults to material data.
    workers : int
        Native assembly threads.
    """

    def __init__(self, *, mesh, conductivity=None, workers=1):
        super().__init__(mesh=mesh, coefficient=conductivity, kind="thermal", workers=workers)

    def transient_problem(self, *, heat_capacity: ArrayLike, atol: float = 0) -> PDEProblem:
        """Assemble a snapshot of the configured heat equation.

        Parameters
        ----------
        heat_capacity : array_like
            Positive volumetric heat capacity in J/(m³ K), scalar or per cell.
        atol : float
            Absolute free residual tolerance in W (W/m in 2D).

        Returns
        -------
        PDEProblem
            Supply initial nodal temperatures in K and times in seconds to
            integrate. Sources, film coefficients and boundaries stay fixed.
        """
        capacity = _coefficient(values=_magnitude(heat_capacity, "J/(m**3*K)"), count=len(self.source), name="heat_capacity")
        if np.any(capacity <= 0):
            raise ValueError("Volumetric heat capacity must be positive")
        operator = self.space.stiffness(coefficient=self.coefficient, workers=self.workers)
        load = self.space.integral_weights(coefficient=self.source)
        if self._robin.any():
            operator = operator + self.space.boundary_mass(coefficient=self._robin, workers=self.workers)
        if self._inward.any():
            load += self.space.integral_weights(coefficient=self._inward, boundary=True)
        fixed = np.flatnonzero(self._fixed)
        return PDEProblem(operator=operator, mass=self.space.mass(coefficient=capacity, workers=self.workers), load=load, dofs=fixed, values=self._values[fixed], atol=atol)

    def goal_weights(self, *, nodes: ArrayLike) -> np.ndarray:
        """Estimate cell influence on a mean nodal temperature using an adjoint.

        Parameters
        ----------
        nodes : array_like
            Distinct indices of monitored nodes. Prescribed values have
            zero differential. Use the current maximizers for a frozen peak.

        Returns
        -------
        ndarray
            Normalized range of the unit-output dual field in each cell.
            Use as a marking weight, not a bound on output error.
        """
        indices = np.asarray(nodes)
        if indices.ndim != 1 or not indices.size or indices.dtype.kind not in "iu" or indices.min() < 0 or indices.max() >= len(self._fixed) or len(np.unique(indices)) != len(indices):
            raise ValueError("Select distinct nodes in the current mesh")
        operator = self.space.matrix_free(diffusion=self.coefficient, boundary=self._robin, workers=self.workers)
        operator._fixed = self._fixed.astype(bool)
        load = np.zeros(len(self._fixed))
        load[indices] = 1 / len(indices)
        load[operator._fixed] = 0
        dual = operator.solve(rhs=load, rtol=1e-7, max_iterations=2000)
        variation = np.ptp(dual[self.space.cells], axis=1)
        return variation / (variation.max() or 1.0)

    def set_temperature(self, *, boundary, temperature):
        """Prescribe nodal temperatures in K."""
        self.set_dirichlet(boundary=boundary, value=temperature)

    def add_heat_source(self, *, power_density, region=None):
        """Add volumetric heating in W/m³ on all cells or one named region."""
        self.add_source(density=power_density, region=region)

    def add_joule_heating(self, *, current: StaticField):
        """Transfer integrated DC dissipation as a cellwise thermal source."""
        current.check_mesh(space=self.space)
        self.add_heat_source(power_density=current.joule_heating)


class ElectrostaticSolver(SteadySolver):
    """Electrostatic potential from free charge and isotropic permittivity.

    Parameters
    ----------
    mesh : FunctionSpace or WaveguideMesh
        Triangular or tetrahedral domain in meters.
    permittivity : array_like or mapping, optional
        Relative static permittivity, scalar, per cell or by region.
        Defaults to material data. Use add_source for charge in C/m³.
    workers : int
        Native assembly threads.
    """

    def __init__(self, *, mesh, permittivity=None, workers=1):
        super().__init__(mesh=mesh, coefficient=permittivity, kind="electrostatic", workers=workers)

    def set_voltage(self, *, boundary, voltage):
        """Prescribe electrode potential in volts."""
        self.set_dirichlet(boundary=boundary, value=voltage)


class CurrentSolver(SteadySolver):
    """DC potential and Joule dissipation in a conducting domain.

    Parameters
    ----------
    mesh : FunctionSpace or WaveguideMesh
        Triangular or tetrahedral domain in meters.
    conductivity : array_like or mapping, optional
        Positive electrical conductivity in S/m. Defaults to material data.
    workers : int
        Native assembly threads.
    """

    def __init__(self, *, mesh, conductivity=None, workers=1):
        super().__init__(mesh=mesh, coefficient=conductivity, kind="current", workers=workers)

    def set_voltage(self, *, boundary, voltage):
        """Prescribe electrode potential in volts."""
        self.set_dirichlet(boundary=boundary, value=voltage)
