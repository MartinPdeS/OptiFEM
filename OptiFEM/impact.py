"""Small-strain elastodynamics for prescribed impact force histories."""

import numpy as np
from .mixed import ConstrainedSystem
from .space import SparseMatrix


def impact_response(*, solid, forces, density, duration, steps, pulse, progress=None):
    """Integrate a half-sine pulse followed by undamped vibration, in SI.

    Start at rest and use Newmark average acceleration with a consistent mass
    matrix. The prescribed force is the pulse peak, not a contact law. Return
    displacements in metres and mechanical energies in joules including t=0.
    """
    forces = np.asarray(forces, dtype=float)
    if solid.method != "direct" or forces.shape != solid.space.points.shape or not np.isfinite(forces).all():
        raise ValueError("Provide finite nodal forces on a direct elastic solid.")
    if type(steps) is not int or steps < 4 or not 0 < density < np.inf or not 0 < pulse <= duration < np.inf:
        raise ValueError("Check density, duration, pulse width and step count.")
    dt = duration / steps
    if pulse < 4 * dt:
        raise ValueError("Resolve the pulse with at least four time steps.")
    mass = solid.space.mass(coefficient=density)
    zero = mass * 0.0
    inertia = SparseMatrix.from_blocks(blocks=[[mass if i == j else zero for i in range(3)] for j in range(3)])
    stiffness = solid.matrix
    solver = ConstrainedSystem(matrix=inertia + stiffness * (dt**2 / 4), dofs=solid.fixed)
    load = forces.T.ravel()
    displacement = np.zeros_like(load)
    velocity = np.zeros_like(load)
    acceleration = np.zeros_like(load)
    history = np.zeros((steps + 1, *forces.shape))
    energy = np.zeros(steps + 1)
    for i in range(1, steps + 1):
        if progress:
            progress(stage=f"Elastic pulse · {i}/{steps}")
        force = load * (np.sin(np.pi * i * dt / pulse) if i * dt < pulse else 0.0)
        predicted = displacement + dt * velocity + (dt**2 / 4) * acceleration
        following = solver.solve(rhs=force - stiffness @ predicted).values
        displacement = predicted + (dt**2 / 4) * following
        velocity = velocity + (dt / 2) * (acceleration + following)
        acceleration = following
        history[i] = displacement[solid.indices]
        energy[i] = 0.5 * (velocity @ (inertia @ velocity) + displacement @ (stiffness @ displacement))
    return history, energy
