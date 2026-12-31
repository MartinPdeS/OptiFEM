"""Small-strain structural demonstrations in SI units."""

import numpy as np
from .forms import AffineElements
from .mixed import ConstrainedSystem
from .energy_devices import _plane


def fatigue_life(*, stress, strength, exponent, cycles):
    """Basquin life under fully reversed constant-amplitude equivalent stress."""
    if strength <= 0 or not -1 < exponent < 0 or cycles <= 0 or np.any(stress < 0):
        raise ValueError("Check fatigue strength, Basquin exponent, stress and cycle count.")
    damage = 2 * cycles * (stress / strength) ** (-1 / exponent)
    if not np.isfinite(damage).all() or damage.max() <= 0:
        raise ValueError("Use a nonzero elastic cyclic load within the material law range.")
    return damage, cycles / damage.max()


def plastic_loading(*, solid, forces, yield_stress, hardening, steps, progress=None):
    """Incremental J2 radial return with linear isotropic hardening.

    Solve equilibrium by fixed-point iteration of the plastic eigenstrain,
    always returning from the last accepted step. Reject nonconvergence.
    """
    if yield_stress <= 0 or hardening <= 0 or type(steps) is not int or not 1 <= steps <= 100:
        raise ValueError("Check yield, hardening and load steps.")
    strain = np.zeros((len(solid.mu), 3, 3))
    equivalent = np.zeros(len(strain))
    for step in range(1, steps + 1):
        if progress:
            progress(stage=f"Plastic load increment {step}/{steps}")
        estimate = strain
        for _ in range(250):
            result = solid.solve(nodal_force=forces * (step / steps), imposed_strain=estimate)
            deviator = result.stress - np.trace(result.stress, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
            trial = deviator + 2 * solid.mu[:, None, None] * (estimate - strain)
            vm = np.sqrt(1.5 * np.sum(trial**2, axis=(1, 2)))
            increment = np.maximum(0, vm - yield_stress - hardening * equivalent) / (3 * solid.mu + hardening)
            update = strain + (1.5 * increment / np.maximum(vm, 1e-30))[:, None, None] * trial
            if np.max(np.abs(update - estimate)) < 1e-10:
                break
            estimate = update
        else:
            raise ValueError("Plastic equilibrium did not converge. Reduce the traction or increase hardening.")
        strain = update
        equivalent += increment
    return result, equivalent


def shear_fracture(*, mesh, modulus, toughness, scale, opening, notch, steps, progress=None):
    """Anti-plane mode III AT2 phase field with irreversible energy history.

    A horizontal precrack starts at the left edge. Impose opposite out-of-plane
    displacements on the upper and lower boundaries. Return damage by load step.
    """
    x, y = (mesh.points - mesh.points.min(axis=0)).T
    if not (0 < notch < 1 and min(modulus, toughness, scale, opening) > 0 and 1 <= steps <= 60):
        raise ValueError("Check crack and material parameters.")
    if np.sqrt(2 * mesh.measures.max()) > scale:
        raise ValueError("Refine the mesh to resolve the regularization length.")
    lower, _ = _plane(mesh, "y_min")
    upper, _ = _plane(mesh, "y_max")
    seed = np.flatnonzero((x <= notch * x.max()) & (abs(y - y.max() / 2) < scale * 0.4))
    if not len(seed):
        raise ValueError("Refine the notch.")
    fracture = mesh.stiffness(coefficient=toughness * scale)
    damage = np.zeros(len(x))
    damage[seed] = 1
    history = np.zeros(len(mesh.cells))
    frames = [damage.copy()]
    basis = AffineElements(space=mesh)
    for step in range(1, steps + 1):
        if progress:
            progress(stage=f"Crack load increment {step}/{steps}")
        imposed = np.r_[-np.ones(len(lower)), np.ones(len(upper))] * opening * step / (2 * steps)
        for _ in range(120):
            stiffness = modulus * ((1 - damage[mesh.cells].mean(axis=1)) ** 2 + 1e-6)
            system = ConstrainedSystem(matrix=mesh.stiffness(coefficient=stiffness), dofs=np.r_[lower, upper], values=imposed)
            displacement = system.solve(rhs=np.zeros(len(x))).values
            gradient = basis.gradient(values=displacement)
            energy = np.maximum(history, modulus * (gradient**2).sum(axis=1))
            matrix = fracture + mesh.mass(coefficient=toughness / scale + energy)
            state = ConstrainedSystem(matrix=matrix, dofs=seed, values=1.0).solve(rhs=mesh.integral_weights(coefficient=energy))
            updated = np.maximum(frames[-1], np.clip(state.values, 0, 1))
            change = np.max(abs(damage - updated))
            damage = updated
            if change < 1e-5:
                break
        else:
            raise ValueError("Damage iteration did not converge. Reduce loading or increase the load steps.")
        history = energy
        frames.append(damage.copy())
    return np.array(frames), displacement, stiffness[:, None] * gradient
