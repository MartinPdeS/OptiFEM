"""Equilibrium space charge, acoustic focusing and reduced fluid models."""

import numpy as np
from .forms import AffineElements
from .mixed import ConstrainedSystem
from .energy_devices import _diagonal, _plane


def space_charge(*, mesh, density, thermal_voltage, doping=None, wall_bias=0):
    """Equilibrium silicon junction or fixed-ion Boltzmann electron sheath.

    With signed nodal doping, density is the intrinsic carrier concentration
    and both carriers are in thermal equilibrium. Without doping, density is
    the uniform ion concentration and the negative electrode is at minus X.
    """
    if density <= 0 or thermal_voltage <= 0:
        raise ValueError("Use positive carrier density and thermal voltage.")
    junction = doping is not None
    charge = 1.602176634e-19
    epsilon = 8.8541878128e-12 * (11.7 if junction else 1)
    left, _ = _plane(mesh, "x_min")
    right, _ = _plane(mesh, "x_max")
    fixed = np.r_[left, right]
    x = mesh.points[:, 0]
    background = np.broadcast_to(np.asarray(doping if junction else density, float), x.shape)
    if junction:
        u = np.arcsinh(background / (2 * density))
    else:
        u = wall_bias / thermal_voltage * (x.max() - x) / np.ptp(x)
    if np.max(abs(u)) > 40:
        raise ValueError("Reduce the bias or density ratio.")
    weights = mesh.integral_weights() * charge
    K = mesh.stiffness(coefficient=epsilon * thermal_voltage)
    for _ in range(90):
        electrons = density * np.exp(u)
        positive = density * np.exp(-u) if junction else background
        excess = positive - electrons + (background if junction else 0)
        rhs = weights * excess - K @ u
        derivative = weights * (electrons + (positive if junction else 0))
        update = ConstrainedSystem(matrix=K + _diagonal(derivative), dofs=fixed).solve(rhs=rhs).values
        if np.max(abs(update)) < 1e-9:
            break
        u += update / max(1, np.max(abs(update)))
    else:
        raise ValueError("Poisson–Boltzmann solve did not converge.")
    phi = u * thermal_voltage
    field = -AffineElements(space=mesh).gradient(values=phi)
    return dict(potential=phi, electrons=electrons, positive=positive, charge=charge * excess, field=field, change=np.max(abs(update)))


def phased_pressure(*, mesh, frequency, speed, pressure, loss, elements, focus, steering):
    """Segmented piston array at -X with spherical delay and damped rigid cavity.

    Focus is the axial focal distance in metres. Steering is in radians.
    """
    if min(frequency, speed, focus) <= 0 or loss < 0 or type(elements) is not int or elements < 2:
        raise ValueError("Check transducer frequency, focus, speed, loss and element count.")
    nodes, phase = array_phase(mesh=mesh, frequency=frequency, speed=speed, elements=elements, focus=focus, steering=steering)
    k = 2 * np.pi * frequency / speed
    drive = pressure * phase
    A = mesh.stiffness() - mesh.mass() * (k * k * (1 + 1j * loss))
    return ConstrainedSystem(matrix=A, dofs=nodes, values=drive).solve(rhs=np.zeros(len(mesh.points), complex)).values


def sloshing_mode(*, points, mode, amplitude, density, phases):
    """Linear gravity wave in a rectangular tank with rigid sides and bottom."""
    x, y = (points - points.min(axis=0)).T
    depth = y.max()
    k = mode * np.pi / x.max()
    if mode < 1 or density <= 0 or phases < 4 or amplitude <= 0 or k * amplitude > 0.2 or amplitude > 0.2 * depth or k * depth > 300:
        raise ValueError("Use small-amplitude waves and a resolved rectangular tank.")
    omega = np.sqrt(9.80665 * k * np.tanh(k * depth))
    shape = np.cos(k * x) * np.cosh(k * y) / np.cosh(k * depth)
    phase = np.linspace(0, 2 * np.pi, phases + 1)
    pressure = density * 9.80665 * amplitude * np.cos(phase[:, None]) * shape
    return pressure, omega / (2 * np.pi)


def nozzle_flow(*, position, ratio, shock, temperature, pressure):
    """Choked ideal air in a quasi-1D parabolic duct with specified shock location.

    Position is normalized axial distance. Throat at 0.5. The back pressure
    follows from normal-shock jump conditions and downstream area expansion.
    """
    if not (1 < ratio <= 20 and 0.5 < shock < 1 and min(temperature, pressure) > 0):
        raise ValueError("Check area ratio, stagnation conditions and shock location.")
    x = np.asarray(position)
    area = 1 + (ratio - 1) * (2 * x - 1) ** 2
    throat = 1 + (ratio - 1) * (2 * shock - 1) ** 2

    def mach(target, supersonic):
        lo = np.where(supersonic, 1.0, 1e-6)
        hi = np.where(supersonic, 10.0, 1.0)
        for _ in range(55):
            mid = (lo + hi) / 2
            factor = ((5 + mid**2) / 6) ** 3 / mid
            below = (factor < target) == supersonic
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        return (lo + hi) / 2

    m1 = mach(throat, True)
    m2 = np.sqrt((1 + 0.2 * m1 * m1) / (1.4 * m1 * m1 - 0.2))
    recovery = ((5 + m2 * m2) / 6) ** 3 / (m2 * throat)
    downstream = x >= shock
    M = mach(np.where(downstream, area * recovery, area), (x > 0.5) & ~downstream)
    T = temperature / (1 + 0.2 * M * M)
    P = pressure * np.where(downstream, recovery, 1) * (T / temperature) ** 3.5
    velocity = M * np.sqrt(1.4 * 287.05 * T)
    flow = P / (287.05 * T) * velocity * area
    return dict(mach=M, temperature=T, pressure=P, speed=velocity, recovery=recovery, imbalance=np.ptp(flow) / flow.mean())


def array_phase(*, mesh, frequency, speed, elements, focus, steering):
    """Return left-edge nodes and focusing phasors in the exp(-iωt) convention."""
    if min(frequency, speed, focus) <= 0 or type(elements) is not int or not 2 <= elements <= len(mesh.points):
        raise ValueError("Check element count, speed, frequency and focal depth.")
    nodes, _ = _plane(mesh, "x_min")
    y = mesh.points[nodes, 1]
    pitch = np.ptp(y) / elements
    index = np.minimum(((y - y.min()) / pitch).astype(int), elements - 1)
    if np.min(np.bincount(index, minlength=elements)) < 2:
        raise ValueError("Resolve each array element with at least two boundary nodes.")
    k = 2 * np.pi * frequency / speed
    centre = (index + 0.5 - elements / 2) * pitch
    path = np.hypot(focus, centre - focus * np.tan(steering))
    return nodes, np.exp(-1j * k * (path - focus))
