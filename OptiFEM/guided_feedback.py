"""Typed feedback on a material cross-section, in SI units."""

from dataclasses import dataclass
import numpy as np

from ._native import ConvergenceError
from .coupling import FieldTransfer
from .forms import AffineElements
from .maxwell import solve_vector_modes
from .mixed import ConstrainedSystem, MixedSpace
from .multiphysics import ThermalSolver, CurrentSolver
from .space import FunctionSpace
from .workflows import PhysicsBlock, connect_physics


class PlaneStrain:
    """Reusable isotropic P1 plane-strain system, with one fully clamped face."""

    def __init__(self, *, space, young, poisson, expansion, clamp):
        self.forms = AffineElements(space=space)
        n = len(space.cells)
        e, v, alpha = [np.broadcast_to(np.asarray(x, float), (n,)) for x in (young, poisson, expansion)]
        if self.forms.dimension != 2 or not np.isfinite([e, v, alpha]).all() or min(e) <= 0 or min(v) <= -1 or max(v) >= 0.5:
            raise ValueError("Check plane-strain elastic coefficients.")
        mu = e / (2 * (1 + v))
        lam = 2 * mu * v / (1 - 2 * v)
        g = self.forms.gradients
        self.thermal = (3 * lam + 2 * mu) * alpha * space.measures
        local = np.einsum("cia,cjb,c->caibj", g, g, lam)
        local += np.einsum("cib,cja,c->caibj", g, g, mu)
        local += np.einsum("cik,cjk,ab,c->caibj", g, g, np.eye(2), mu)
        local *= space.measures[:, None, None, None, None]
        mixed = MixedSpace(space=space, fields={"u": 2})
        self.ids = mixed.dofs(field="u")
        fixed = np.unique(space.boundary_facets[space.face_indices(name=clamp)])
        if len(fixed) < 2:
            raise ValueError("Select an exterior clamp edge.")
        self.system = ConstrainedSystem(matrix=mixed.assemble(blocks={("u", "u"): local.reshape(n, 6, 6)}), dofs=self.ids[fixed].ravel())

    def solve(self, *, rise):
        """Return nodal x,y displacement in m for nodal temperature change in K."""
        cells = self.forms.cells
        load = np.zeros_like(self.ids, dtype=float)
        pressure = self.thermal * np.asarray(rise)[cells].mean(1)
        np.add.at(load, cells, pressure[:, None, None] * self.forms.gradients)
        rhs = np.empty(load.size)
        rhs[self.ids] = load
        return self.system.solve(rhs=rhs).values[self.ids]


@dataclass(frozen=True)
class ScalarLaw:
    """Auxiliary K field with insulated walls and zero initial rise.

    C du/dt - div(k grad u) + r u = source + drive * (T - bath).
    Heat receives return_gain * u and the optical index receives index_gain * u.
    k is W/(m K), C is J/(m³ K), r and thermal gains are W/(m³ K),
    source is W/m³ and index_gain is 1/K. Coefficients may be cell arrays.
    """

    name: str
    conductivity: object
    reaction: object
    source: object = 0.0
    drive: object = 0.0
    return_gain: object = 0.0
    index_gain: object = 0.0
    capacity: object = 1e6
    substeps: int = 1
    refine: bool = False


def solve_guided_feedback(
    *,
    section,
    wavelength,
    target_index,
    power,
    heat_boundaries,
    conductivity,
    thermo_optic,
    source=0.0,
    conversion=1.0,
    current=None,
    bath=293.15,
    capacity=1e6,
    young=70e9,
    poisson=0.2,
    expansion=0.0,
    clamp="y_min",
    motion="fixed",
    heat_refine=False,
    solid_refine=False,
    transfer="conservative",
    laws=(),
    order=1,
    method="anderson",
    tolerance=1e-6,
    iterations=40,
    relaxation=1.0,
    duration=0.0,
    steps=1,
    heat_substeps=1,
    cell_limit=50000,
    retry=True,
    progress=None,
):
    """Solve a powered forward waveguide with thermal and mechanical feedback.

    All coefficients in SI, scalar or per reference triangle. Temperatures
    on the four faces are specified via (kind,value,ambient) in x-/x+/y-/y+
    order. Fixed, film and inward flux conditions follow ThermalSolver.
    Optical and elastic equilibria are quasi-static. Backward Euler
    substeps hold the iterated endpoint forcing over a macro interval.
    Reference-frame heat transport assumes small strain. Optical phasors
    use exp(i beta z - i omega t). Energy deposition uses centroid fields.
    """
    base = section.space
    if base.order != 1 or base.points.shape[1] != 2 or motion not in ("fixed", "move", "remesh") or transfer not in ("conservative", "interpolate"):
        raise ValueError("Check section mesh, transfer rule and geometry update.")
    if not (0 < power < np.inf and 0 < wavelength < np.inf and 0 < bath < np.inf and 0 <= duration < np.inf and 0 < tolerance < 1):
        raise ValueError("Invalid input power, wavelength, temperature, duration or tolerance.")
    if len(heat_boundaries) != 4 or type(steps) is not int or steps < 1 or (not duration and steps != 1) or method not in ("anderson", "segregated", "newton_krylov"):
        raise ValueError("Check boundary conditions and coupled solver controls.")
    if any(type(n) is not int or n < 1 for n in [heat_substeps, *(law.substeps for law in laws)]):
        raise ValueError("Substep counts must be positive integers.")
    if len(base.cells) > cell_limit:
        raise ValueError("Base mesh exceeds feedback cell budget.")
    cold = section.refractive_index(wavelength=wavelength)
    if np.any(cold.imag < 0):
        raise ValueError("Use passive scalar optical media.")
    dt = duration / steps if duration else None
    spaces = {"optics": base}
    parents = {"optics": np.arange(len(base.cells))}
    blocks, links = {}, {}
    latest = {}
    frames, history = [], []
    anchor = None
    nsolves = 0

    def add_mesh(name, refine):
        mesh = base.refine(marked=np.arange(len(base.cells))) if refine else base
        if len(mesh.cells) > cell_limit:
            raise ValueError(f"{name} mesh exceeds feedback cell budget.")
        spaces[name] = mesh
        parents[name] = mesh.parent_cells if refine else parents["optics"]
        return mesh

    def coefficient(value, name):
        values = np.broadcast_to(np.asarray(value, float), (len(base.cells),))
        if not np.isfinite(values).all():
            raise ValueError("Supply finite material coefficients.")
        return values[parents[name]]

    heat = add_mesh("heat", heat_refine)
    fraction = coefficient(conversion, "optics")
    if min(fraction) < 0 or max(fraction) > 1:
        raise ValueError("Require optical heat conversion between zero and one.")
    dn = coefficient(thermo_optic, "optics")
    shifts = {}
    returns = {}
    if motion != "fixed" or np.any(expansion):
        solid = add_mesh("solid", solid_refine)
        elastic = PlaneStrain(space=solid, young=coefficient(young, "solid"), poisson=coefficient(poisson, "solid"), expansion=coefficient(expansion, "solid"), clamp=clamp)
        blocks["solid"] = PhysicsBlock(lambda current, *_: elastic.solve(rise=current["rise"]), "m", {"rise": "K"})
        links["solid"] = {"rise": "heat"}

    def operator(mesh, k, c, substeps, reaction=0.0, boundaries=None):
        matrix = None
        load = np.zeros(len(mesh.points))
        fixed = np.array([], dtype=int)
        prescribed = 0.0
        if boundaries is not None:
            model = ThermalSolver(mesh=mesh, conductivity=k)
            for face, (kind, value, ambient) in zip(("x_min", "x_max", "y_min", "y_max"), boundaries, strict=True):
                if kind == "fixed":
                    model.set_temperature(boundary=face, temperature=value)
                elif kind == "film":
                    model.set_robin(boundary=face, coefficient=value, ambient=ambient)
                elif kind == "flux":
                    model.set_neumann(boundary=face, flux=value)
                elif kind != "free":
                    raise ValueError("Unknown thermal wall condition.")
            problem = model.transient_problem(heat_capacity=c)
            fixed = problem.dofs
            if not len(fixed) and not any(b[0] == "film" for b in boundaries) and not dt:
                raise ValueError("A steady heat problem needs a thermal anchor.")
            prescribed = problem.values - bath
            matrix = problem.operator
            load = problem.load - matrix @ np.full(len(mesh.points), bath)
        else:
            matrix = mesh.stiffness(coefficient=k) + mesh.mass(coefficient=reaction)
        if np.min(k) <= 0 or np.min(c) <= 0 or np.min(reaction) < 0:
            raise ValueError("Check positive conductivity, capacity and nonnegative reaction.")
        storage = mesh.mass(coefficient=c * (substeps / dt)) if dt else None
        system = ConstrainedSystem(matrix=matrix + storage if dt else matrix, dofs=fixed, values=prescribed)

        def advance(previous, forcing):
            value = previous
            for _ in range(substeps if dt else 1):
                rhs = load + forcing
                if dt:
                    rhs += storage @ value
                value = system.solve(rhs=rhs).values
            return value

        return advance

    for law in laws:
        name = law.name
        if not name or name in spaces or name in ("solid", "state", "rise", "absorption", "electrical", "current"):
            raise ValueError("Use unique auxiliary field names.")
        mesh = add_mesh(name, law.refine)
        advance = operator(mesh, coefficient(law.conductivity, name), coefficient(law.capacity, name), law.substeps, coefficient(law.reaction, name))
        forcing = mesh.integral_weights(coefficient=coefficient(law.source, name))
        driving = mesh.mass(coefficient=coefficient(law.drive, name))

        def custom(current, previous, time, dt, *, integrate=advance, f=forcing, g=driving):
            return integrate(previous["state"], f + g @ current["rise"])

        blocks[name] = PhysicsBlock(custom, "K", {"rise": "K"})
        links[name] = {"rise": "heat"}
        if np.any(law.return_gain):
            returns[name] = heat.mass(coefficient=coefficient(law.return_gain, "heat"))
        if np.any(law.index_gain):
            shifts[name] = coefficient(law.index_gain, "optics")

    advance_heat = operator(heat, coefficient(conductivity, "heat"), coefficient(capacity, "heat"), heat_substeps, boundaries=heat_boundaries)
    applied = heat.integral_weights(coefficient=coefficient(source, "heat"))
    mass = heat.integral_weights()
    base_mass = base.integral_weights()

    if current is not None:
        sigma, slope, conditions = current
        conductivity0 = coefficient(sigma, "optics")
        resistivity = coefficient(slope, "optics")
        spaces["current"] = base

        def joule(inputs, previous, time, dt):
            scale = 1 + resistivity * inputs["rise"][base.cells].mean(1)
            if np.min(scale) <= 0:
                raise ValueError("Nonpositive electrical resistivity.")
            dc = CurrentSolver(mesh=base, conductivity=conductivity0 / scale)
            for face, (kind, value) in zip(("x_min", "x_max", "y_min", "y_max"), conditions, strict=True):
                if kind == "fixed":
                    dc.set_voltage(boundary=face, voltage=value)
                elif kind == "flux":
                    dc.set_neumann(boundary=face, flux=value)
                elif kind != "free":
                    raise ValueError("Unknown electrical boundary.")
            state = dc.solve()
            latest["voltage"] = state.values
            latest["joule"] = float(state.dissipated_power)
            return base.integral_weights(coefficient=state.joule_heating) / base_mass

        blocks["current"] = PhysicsBlock(joule, "W/m^3", {"rise": "K"})
        links["current"] = {"rise": "heat"}

    def thermal(current, previous, time, dt):
        loading = current["absorption"] * mass
        latest["deposited"] = float(loading.sum())
        rhs = loading + applied
        if "electrical" in current:
            rhs += current["electrical"] * mass
        for key, term in returns.items():
            rhs += term @ current[key]
        return advance_heat(previous["state"], rhs)

    densities = {"absorption": "optics"}
    if current is not None:
        densities["electrical"] = "current"
    blocks["heat"] = PhysicsBlock(thermal, "K", {**dict.fromkeys(densities, "W/m^3"), **dict.fromkeys(returns, "K")}, tuple(densities) if transfer == "conservative" else ())
    links["heat"] = {**densities, **{k: k for k in returns}}
    ports = dict.fromkeys(shifts, "K")
    if np.any(dn):
        ports["rise"] = "K"
    if motion != "fixed":
        ports["solid"] = "m"
    links["optics"] = {k: "heat" if k == "rise" else k for k in ports}

    def optical(current, previous, time, dt):
        nonlocal nsolves, anchor
        nsolves += 1
        if progress:
            progress(time, nsolves)
        index = cold.copy()
        if "rise" in current:
            index = index + dn * current["rise"][base.cells].mean(1)
        for key, gain in shifts.items():
            index += gain * current[key][base.cells].mean(1)
        if np.min(index.real) <= 0:
            raise ValueError("Index response crossed zero. Check material gains.")
        moved = base
        if motion != "fixed":
            points = base.points + current["solid"]
            vertices = points[base.cells]
            if np.any(np.linalg.det(vertices[:, 1:] - vertices[:, :1]) * np.linalg.det(base.points[base.cells[:, 1:]] - base.points[base.cells[:, :1]]) <= 0):
                raise ValueError("Inverted optical element. Reduce loading or refine the initial mesh.")
            moved = FunctionSpace(points=points, cells=base.cells)
        mesh = moved
        parent = parents["optics"]
        if motion == "remesh":
            # Rebuild from the displaced reference each pass, never refine a previous iterate.
            mesh = moved.refine(marked=np.arange(len(base.cells)))
            parent = mesh.parent_cells
            if len(parent) > cell_limit:
                raise ValueError("Remeshed optical grid exceeds feedback cell budget.")
        modes = solve_vector_modes(space=mesh, wavelength=wavelength, target_index=target_index, refractive_index=index[parent], count=1, order=order).normalized(power=power)
        e = modes.electric[:, :, 0]
        area = mesh.measures
        mean = np.zeros((len(base.cells), 3), complex)
        np.add.at(mean, parent, e * area[:, None])
        mean /= moved.measures[:, None]
        weighted = mean * np.sqrt(base.measures[:, None])
        weighted /= np.linalg.norm(weighted)
        if anchor is None:
            anchor = weighted
        overlap = abs(np.vdot(anchor, weighted))
        if overlap < 0.7:
            raise ValueError("Optical mode changed branch. Adjust the target index or reduce the load.")
        q = np.pi / wavelength / 376.730313668 * np.imag(index[parent] ** 2) * np.sum(abs(e) ** 2, axis=1)
        watts = np.bincount(parent, weights=q * area, minlength=len(base.cells))
        reference = watts * fraction / base.measures
        latest.update(modes=modes, mesh=mesh, parent=parent, absorbed=float(watts.sum()), converted=float(watts @ fraction), overlap=float(overlap), density=q, index=index)
        return base.integral_weights(coefficient=reference) / base_mass

    blocks["optics"] = PhysicsBlock(optical, "W/m^3", ports)
    graph = connect_physics(blocks=blocks, links=links, meshes=spaces)
    fields = {key: np.zeros((len(mesh.points), 2) if key == "solid" else len(mesh.points)) for key, mesh in spaces.items()}
    absolute = {k: tolerance * (1e-9 if k == "solid" else 1.0 if k == "optics" else 1e-3) for k in fields}
    projectors = {key: FieldTransfer(source=mesh, target=base) for key, mesh in spaces.items() if mesh is not base}
    retries = 0
    for step in range(1, steps + 1):
        for attempt in range(2 if retry else 1):
            try:
                accepted = graph.solve(initial=fields, method=method if not attempt else "segregated", rtol=tolerance, atol=absolute, iterations=iterations, relaxation=relaxation if not attempt else min(0.5, relaxation / 2), time=step * (dt or 0), dt=dt)
                break
            except ConvergenceError:
                if attempt or not retry:
                    raise
                retries += 1
        fields = accepted.fields
        mapped = {key: projectors[key].apply(values=value) if key in projectors else value for key, value in fields.items()}
        if np.min(fields["heat"]) + bath <= 0:
            raise ValueError("Temperature must remain positive.")
        history.append(accepted.history)
        frames.append(dict(time=accepted.time, temperature=mapped["heat"] + bath, neff=complex(latest["modes"].effective_indices[0]), absorbed=latest["absorbed"], deposited=latest["deposited"]))
    # Project final optical results to reference cells for overlay and comparisons.
    modes = latest["modes"]
    parent = latest["parent"]
    area = latest["mesh"].measures
    weights = area / np.bincount(parent, weights=area)[parent]
    phasors = np.column_stack([modes.electric[:, :, 0], modes.magnetic[:, :, 0]])
    display = np.zeros((len(base.cells), 6), complex)
    np.add.at(display, parent, phasors * weights[:, None])
    intensity = np.bincount(parent, weights=weights * np.sum(abs(phasors[:, :3]) ** 2, axis=1))
    latest.update(phasors=display, intensity=intensity, heating=np.bincount(parent, weights=area * latest["density"]) * fraction / base.measures)
    return dict(**latest, fields=mapped, history=history, frames=frames, retries=retries, solves=nsolves, counts={name: len(space.cells) for name, space in spaces.items()})
