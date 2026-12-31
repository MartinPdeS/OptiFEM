"""Planar energy conversion models. All arguments and results use SI units."""

import numpy as np
from .forms import AffineElements
from .mixed import ConstrainedSystem
from .space import SparseMatrix


def _plane(mesh, name):
    facets = mesh.face_indices(name=name)
    if not len(facets):
        raise ValueError(f"No mesh facets on {name}.")
    mask = np.zeros(len(mesh.boundary_facets))
    mask[facets] = 1
    return np.unique(mesh.boundary_facets[facets]), mesh.integral_weights(boundary=True, coefficient=mask)


def _diagonal(data):
    ids = np.arange(len(data))
    return SparseMatrix.from_coo(size=len(ids), rows=ids, columns=ids, values=data)


def charge_electrode(*, mesh, diffusivity, current, exchange, capacity, initial, duration, steps, resistivity, cooling, ambient):
    """Planar intercalation with constant applied current at +X.

    Backward Euler with a lumped mass. Symmetric Butler-Volmer kinetics with
    constant exchange current and an areal lumped heat balance including
    through-thickness ohmic loss. The remaining boundaries block species.
    """
    if not (0 < initial < 1 and min(exchange, capacity, duration, ambient) > 0 and min(cooling, resistivity) >= 0 and np.all(np.asarray(diffusivity) > 0) and type(steps) is int and 1 <= steps <= 500):
        raise ValueError("Check transport, initial filling, thermal parameters and time steps.")
    _, edge = _plane(mesh, "x_max")
    mass = mesh.integral_weights()
    width = np.ptp(mesh.points[:, 0])
    dt = duration / steps
    solver = ConstrainedSystem(matrix=mesh.stiffness(coefficient=diffusivity) + _diagonal(mass / dt))
    charge = 96485.33212
    source = edge * current / (charge * capacity)
    filling = np.full((steps + 1, len(mass)), initial, dtype=float)
    temperature = np.full(steps + 1, ambient, dtype=float)
    # Areal heat capacity for a solid with volumetric capacity 2 MJ/(m³ K).
    thermal_mass = 2e6 * width / dt
    kinetic = 2 * 8.314462618 / charge * np.arcsinh(current / (2 * exchange))
    denominator = thermal_mass + cooling - current * kinetic
    if denominator <= 0:
        raise ValueError("Unstable thermal feedback. Reduce the step or increase cooling.")
    for i in range(steps):
        filling[i + 1] = solver.solve(rhs=mass / dt * filling[i] + source).values
        if filling[i + 1].min() < 0 or filling[i + 1].max() > 1:
            raise ValueError("Local filling left [0,1]. Reduce the charge time or current.")
        temperature[i + 1] = (thermal_mass * temperature[i] + cooling * ambient + current**2 * resistivity * width) / denominator
        if not np.isfinite(temperature[i + 1]):
            raise ValueError("Nonfinite electrode temperature.")
    average = filling @ mass / mass.sum()
    expected = initial + duration * source.sum() / mass.sum()
    return dict(filling=filling, mean=average, temperature=temperature, overpotential=temperature * kinetic, balance=abs(average[-1] - expected))


def induction_rotor(*, mesh, conductivity, frequency, rpm, field, length):
    """Two-pole sinusoidal excitation in the rotor frame, exp(-iωt).

    Impose rotating uniform flux at the outer boundary. The time-averaged
    force uses J cross B* / 2. Integrate the consistent mass for Joule loss.
    The rotor is nonmagnetic with axial current and ideal end connections.
    """
    sigma = np.broadcast_to(np.asarray(conductivity, float), (len(mesh.cells),))
    if min(frequency, length) <= 0 or sigma.min() < 0 or not sigma.any():
        raise ValueError("Use positive frequency and stack length with a conducting rotor.")
    omega = 2 * np.pi * (frequency - rpm / 60)
    x, y = mesh.points.T
    # The mechanical axis is the centre of the bounding rectangle.
    x = x - (x.min() + x.max()) / 2
    y = y - (y.min() + y.max()) / 2
    boundary = np.unique(mesh.boundary_facets)
    M = mesh.mass(coefficient=sigma)
    A = mesh.stiffness(coefficient=1 / (4e-7 * np.pi)) - M * (1j * omega)
    drive = field * (y - 1j * x)
    potential = ConstrainedSystem(matrix=A, dofs=boundary, values=drive[boundary]).solve(rhs=np.zeros(len(x), complex)).values
    gradient = AffineElements(space=mesh).gradient(values=potential)
    B = np.column_stack((gradient[:, 1], -gradient[:, 0]))
    current = 1j * omega * sigma * potential[mesh.cells].mean(axis=1)
    force = 0.5 * (current[:, None] * gradient.conj()).real
    local = potential[mesh.cells]
    loss = 0.5 * sigma * omega**2 * (np.abs(local.sum(axis=1)) ** 2 + (abs(local) ** 2).sum(axis=1)) / 12
    watts = 0.5 * length * omega**2 * np.vdot(potential, M @ potential).real
    # Exact first moment of the linear current on each triangle.
    lever = x[mesh.cells] * gradient[:, 1, None].conj() - y[mesh.cells] * gradient[:, 0, None].conj()
    moment = (lever.sum(axis=1) * local.sum(axis=1) + (lever * local).sum(axis=1)) / 12
    torque = length * mesh.measures @ (0.5 * (1j * omega * sigma * moment).real)
    return dict(flux=B, current=current, force=force, loss=loss, watts=watts, torque=torque, shaft=torque * rpm * np.pi / 30)


def radiating_panel(*, mesh, conductivity, thickness, emissivity, absorbed, surroundings):
    """Thin panel with insulated perimeter and grey emission on one side."""
    if not (0 < emissivity <= 1 and thickness > 0 and surroundings > 0 and np.all(np.asarray(absorbed) >= 0) and np.all(np.asarray(conductivity) > 0)):
        raise ValueError("Check panel properties, loading and radiation temperature.")
    area = mesh.integral_weights()
    load = mesh.integral_weights(coefficient=absorbed)
    k = mesh.stiffness(coefficient=np.asarray(conductivity) * thickness)
    a = emissivity * 5.670374419e-8
    temp = np.full(len(area), (load.sum() / area.sum() / a + surroundings**4) ** 0.25)
    for _ in range(40):
        emission = a * (temp**4 - surroundings**4)
        residual = load - k @ temp - area * emission
        if np.linalg.norm(residual) <= 1e-9 * max(np.linalg.norm(load), 1e-15):
            return temp, emission, abs(area @ emission - load.sum()) / max(load.sum(), 1e-15)
        direction = ConstrainedSystem(matrix=k + _diagonal(4 * a * area * temp**3)).solve(rhs=residual).values
        temp += direction / max(1, np.max(abs(direction) / temp) * 2)
    raise ValueError("Radiation balance did not converge. Check the heat load and mesh.")


def thermoelectric_leg(*, mesh, current, seebeck, conductivity, thermal, hot, load):
    """Constant property Peltier leg, imposed cold-side load and hot-side temperature."""
    if min(thermal, conductivity, hot) <= 0 or current * seebeck < 0:
        raise ValueError("Use positive conductivities, temperature and cooling polarity.")
    left, cold = _plane(mesh, "x_min")
    right, _ = _plane(mesh, "x_max")
    heat = mesh.integral_weights(coefficient=current**2 / conductivity)
    operator = mesh.stiffness(coefficient=thermal) + _diagonal(cold * current * seebeck)
    T = ConstrainedSystem(matrix=operator, dofs=right, values=hot).solve(rhs=heat + cold * load).values
    if T.min() <= 0:
        raise ValueError("Nonphysical junction temperature.")
    g = AffineElements(space=mesh).gradient(values=T)
    q = -thermal * g
    q[:, 0] += seebeck * current * T[mesh.cells].mean(axis=1)
    Tc = T @ cold / cold.sum()
    voltage = current * np.ptp(mesh.points[:, 0]) / conductivity + seebeck * (hot - Tc)
    return T, q, Tc, voltage


def porous_flow(*, mesh, permeability, viscosity, drop):
    """Darcy filtration with insulated sides. Return discharge per unit depth."""
    if viscosity <= 0 or np.any(np.asarray(permeability) <= 0):
        raise ValueError("Permeability and viscosity must be positive.")
    left, _ = _plane(mesh, "x_min")
    right, _ = _plane(mesh, "x_max")
    mobility = np.broadcast_to(np.asarray(permeability) / viscosity, (len(mesh.cells),))
    matrix = mesh.stiffness(coefficient=mobility)
    p = ConstrainedSystem(matrix=matrix, dofs=np.r_[left, right], values=np.r_[np.full(len(left), drop), np.zeros(len(right))]).solve(rhs=np.zeros(len(mesh.points))).values
    velocity = -mobility[:, None] * AffineElements(space=mesh).gradient(values=p)
    flow = matrix @ p
    return p, velocity, flow[left].sum(), -flow[right].sum()
