"""Reduced electrothermal and electromechanical demonstrators on planar meshes."""

import numpy as np
from .energy_devices import induction_rotor
from .field_devices import array_phase
from .machine import swept_structure
from .mixed import ConstrainedSystem


def cooled_drive(*, mesh, rotor, conductivity, frequency, rpm, field, length, cooling, ambient, progress=None):
    """Induction with conductivity feedback, distributed end cooling and a bonded rear support.

    Use aluminium properties in the rotor and still air outside. The elastic
    solve includes centrifugal and electromagnetic body loads, thermal expansion,
    and unstressed frequencies. Ignore bearings, shaft losses and eddy end effects.
    """
    rotor = np.asarray(rotor, bool)
    if not rotor.any() or min(cooling, ambient, conductivity, length) <= 0:
        raise ValueError("Draw a rotor and set positive cooling and conductivity.")
    if rotor.sum() > 6000:
        raise ValueError("Reduce the conducting section to at most 6,000 triangles.")
    exchange = rotor * (2 * cooling / length)
    heat = ConstrainedSystem(matrix=mesh.stiffness(coefficient=np.where(rotor, 205.0, 0.026)) + mesh.mass(coefficient=exchange))
    rise = np.zeros(len(mesh.points))
    for count in range(40):
        if progress:
            progress(stage=f"Rotor temperature feedback {count + 1}")
        sigma = rotor * conductivity / (1 + 0.004 * rise[mesh.cells].mean(axis=1))
        state = induction_rotor(mesh=mesh, conductivity=sigma, frequency=frequency, rpm=rpm, field=field, length=length)
        candidate = heat.solve(rhs=mesh.integral_weights(coefficient=state["loss"])).values
        if candidate.max() > 500:
            raise ValueError("Rotor heating exceeds the material model. Reduce drive or improve cooling.")
        change = np.max(abs(candidate - rise))
        if change < 1e-6:
            rise = candidate
            break
        rise = (rise + candidate) * 0.5
    else:
        raise ValueError("Rotor temperature feedback did not converge.")
    xyz = mesh.points
    radii = xyz[mesh.cells].mean(axis=1) - (xyz.max(axis=0) + xyz.min(axis=0)) / 2
    force = state["force"] + 2700 * (rpm * np.pi / 30) ** 2 * radii
    if progress:
        progress(stage="Solving bonded rotor stress and vibration")
    support = dict(cells=rotor, young=70e9, poisson=0.33, density=2700, expansion=23e-6)
    state.update(swept_structure(space=mesh, length=length, rise=rise, force=force, support=support))
    rejection = length * (mesh.integral_weights(coefficient=exchange) @ rise)
    state.update(temperature=ambient + rise, removed=rejection, change=change)
    return state


def parallel_cells(*, mesh, labels, depth, capacity, current, resistance, initial, ambient, cooling, duration, steps, fade, progress=None):
    """Parallel equivalent circuits with a common bus, distributed heat and cooling jacket.

    Each positive material ID is one cell. The open circuit law is 3 + 1.2 SOC
    volts. Charge capacity is in coulombs per cell. Fade is the fractional
    capacity loss per equivalent cycle at 298.15 K, doubled every 10 K.
    This illustrative degradation indicator does not change capacity mid-pass.
    """
    labels = np.asarray(labels)
    if labels.shape != (len(mesh.cells),) or labels.dtype.kind not in "iu" or labels.min() < 0 or not 1 <= labels.max() <= 24:
        raise ValueError("Draw one to 24 nonoverlapping parallel cells.")
    if not (min(depth, capacity, resistance, ambient, cooling, duration) > 0 and 0 < initial < 1 and 0 <= fade <= 1 and type(steps) is int and 1 <= steps <= 500):
        raise ValueError("Check cell capacity, charge settings and cooling.")
    active = labels > 0
    areas = np.bincount(labels, weights=mesh.measures)[1:]
    if np.any(areas <= 0):
        raise ValueError("Each cell needs a distinct material region.")
    mass = mesh.mass(coefficient=np.where(active, 2.4e6, 1.4e6))
    jacket = mesh.boundary_mass(coefficient=np.full(len(mesh.boundary_facets), cooling))
    dt = duration / steps
    operator = mesh.stiffness(coefficient=np.where(active, 1.5, 4.0)) + jacket + mass * (1 / dt)
    heat = ConstrainedSystem(matrix=operator)
    rise = np.zeros((steps + 1, len(mesh.points)))
    soc = np.full((steps + 1, len(areas)), initial, dtype=float)
    ageing = np.zeros(len(areas))
    generated = removed = 0.0
    for i in range(steps):
        if progress:
            progress(stage=f"Module charging {i + 1}/{steps}")
        local = rise[i, mesh.cells].mean(axis=1)
        means = np.bincount(labels, weights=local * mesh.measures)[1:] / areas + ambient
        # Implicit update of open circuit voltage enforces a single terminal voltage.
        ohms = resistance * np.exp(-0.018 * (means - 298.15))
        conductance = 1 / (ohms + 1.2 * dt / capacity)
        ocv = 3 + 1.2 * soc[i]
        bus = (current + conductance @ ocv) / conductance.sum()
        amps = conductance * (bus - ocv)
        soc[i + 1] = soc[i] + dt * amps / capacity
        if soc[i + 1].min() < 0 or soc[i + 1].max() > 1:
            raise ValueError("Cell charge is outside [0,1]. Reduce current or duration.")
        power = ohms * amps**2
        load = np.r_[0, power / (depth * areas)][labels]
        rise[i + 1] = heat.solve(rhs=mesh.integral_weights(coefficient=load) + (mass @ rise[i]) / dt).values
        if rise[i + 1].max() > 100:
            raise ValueError("Temperature exceeds the capacity model. Reduce current or improve cooling.")
        generated += dt * power.sum()
        removed += dt * depth * (jacket @ rise[i + 1]).sum()
        ageing += fade * abs(amps) * dt / (2 * capacity) * 2 ** ((means - 298.15) / 10)
    stored = depth * (mass @ rise[-1]).sum()
    return dict(temperature=ambient + rise, soc=soc, amps=amps, bus=bus, ageing=ageing, power=load, generated=generated, removed=removed, stored=stored)


def acoustic_heating(*, mesh, frequency, speed, density, loss, elements, focus, steering, voltage, d33, resonance, quality, impedance, thermal, ambient):
    """Thickness oscillator array coupled to fluid pressure through a surface impedance.

    The normalized mechanical response is 1/(1-r²-i r/Q). A real impedance
    loads each piston. Acoustic attenuation deposits heat in a homogeneous
    medium with an isothermal perimeter. Powers are per metre of depth.
    """
    if min(speed, density, frequency, loss, resonance, quality, impedance, thermal, ambient) <= 0:
        raise ValueError("Use positive wave, damping, thermal and transducer properties.")
    omega = 2 * np.pi * frequency
    ratio = frequency / resonance
    amplitude = d33 * voltage / (1 - ratio**2 - 1j * ratio / quality)
    nodes, phase = array_phase(mesh=mesh, frequency=frequency, speed=speed, elements=elements, focus=focus, steering=steering)
    drive = np.zeros(len(mesh.points), complex)
    drive[nodes] = -1j * omega * amplitude * phase
    mask = np.zeros(len(mesh.boundary_facets))
    mask[mesh.face_indices(name="x_min")] = 1
    face = mesh.boundary_mass(coefficient=mask)
    wave = mesh.stiffness() - mesh.mass() * ((omega / speed) ** 2 * (1 + 1j * loss)) - face * (1j * omega * density / impedance)
    pressure = ConstrainedSystem(matrix=wave).solve(rhs=-1j * omega * density * (face @ drive)).values
    velocity = drive - pressure / impedance
    power = 0.5 * np.vdot(pressure, face @ velocity).real
    local = pressure[mesh.cells]
    intensity = (abs(local.sum(axis=1)) ** 2 + (abs(local) ** 2).sum(axis=1)) / 12
    absorption = loss * omega * intensity / (2 * density * speed**2)
    heat = ConstrainedSystem(matrix=mesh.stiffness(coefficient=thermal), dofs=np.unique(mesh.boundary_facets))
    rise = heat.solve(rhs=mesh.integral_weights(coefficient=absorption)).values
    return dict(pressure=pressure, absorption=absorption, temperature=ambient + rise, input_power=power, absorbed=mesh.measures @ absorption, travel=max(abs(velocity[nodes])) / omega)
