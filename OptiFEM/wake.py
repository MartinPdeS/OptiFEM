"""Time-resolved two-dimensional cylinder wake for the digital laboratory."""

import numpy as np


def cylinder_wake(*, reynolds, diameter, speed):
    """Integrate a confined cylinder wake with a D2Q9 lattice and eddy viscosity.

    Parameters
    ----------
    reynolds : float
        Reynolds number based on the inlet speed and cylinder diameter.
    diameter : int
        Lattice intervals across the obstacle.
    speed : float
        Inlet speed in m/s for a 10 mm cylinder.

    Returns
    -------
    dict
        Dimensionless mean drag, output times in seconds and vorticity
        frames in inverse seconds. Periodic transverse boundaries model
        an array. This coarse planar closure cannot recover 3D turbulence.
    """
    if not (100 <= reynolds <= 3900 and 0.1 <= speed <= 2 and diameter in (6, 8, 10)):
        raise ValueError("Outside the cylinder demonstration range.")
    inlet = 0.08
    y, x = np.indices((6 * diameter, 12 * diameter))
    wall = (x - 3 * diameter + 0.5) ** 2 + (y - 3 * diameter + 0.5) ** 2 <= (diameter / 2) ** 2
    directions = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]
    opposite = [0, 3, 4, 1, 2, 7, 8, 5, 6]
    weights = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)[:, None, None]
    cx, cy = np.array(directions).T[:, :, None, None]
    baseline = weights * (1 + 3 * cx * inlet + (4.5 * cx**2 - 1.5) * inlet**2)
    populations = np.broadcast_to(baseline, (9, *wall.shape)).copy()
    populations[:, wall] = weights[:, 0]
    # A short transverse pulse breaks exact reflection symmetry.
    pulse = 0.004 * np.exp(-((x / diameter - 2) ** 2 + (y / diameter - 3) ** 2))
    populations[2] += pulse / 2
    populations[4] -= pulse / 2
    relaxation = 0.5 + 3 * inlet * diameter / reynolds
    frames, times, forces = [], [], []
    stride = 5 * diameter  # All lattices advance 0.4 convective units per frame.
    for step in range(80 * stride):
        density = populations.sum(axis=0)
        u = (populations[1] - populations[3] + populations[5] - populations[6] - populations[7] + populations[8]) / density
        v = (populations[2] - populations[4] + populations[5] + populations[6] - populations[7] - populations[8]) / density
        if step >= 48 * stride and step % stride == 0:
            curl = np.gradient(v, axis=1) - np.gradient(u, axis=0)
            curl[wall] = 0
            frames.append((curl * speed * diameter / (0.01 * inlet)).round(3).tolist())
            times.append(step * 0.01 * inlet / (diameter * speed))
        projection = cx * u + cy * v
        departure = populations - weights * density * (1 + 3 * projection + 4.5 * projection**2 - 1.5 * (u * u + v * v))
        diagonal = departure[5:].sum(axis=0)
        stress = np.sqrt((departure[1] + departure[3] + diagonal) ** 2 + (departure[2] + departure[4] + diagonal) ** 2 + 2 * (departure[5] - departure[6] + departure[7] - departure[8]) ** 2)
        # Smagorinsky viscosity from the non-equilibrium momentum flux.
        tau = 0.5 * (relaxation + np.sqrt(relaxation**2 + 18 * np.sqrt(2) * 0.18**2 * stress / density))
        incident = populations[:, wall]
        if step >= 48 * stride:
            forces.append(4 * np.sum(cx[:, 0] * incident) / (diameter * inlet**2))
        populations -= departure / tau
        populations[:, wall] = incident[opposite]
        for index, (dx, dy) in enumerate(directions[1:], 1):
            populations[index] = np.roll(populations[index], (dy, dx), axis=(0, 1))
        populations[:, :, 0] = baseline[:, :, 0]
        populations[:, :, -1] = populations[:, :, -2]
        if step % stride == 0 and not (density.min() > 0.7 and density.max() < 1.3):
            raise ValueError("Wake left the weakly compressible regime.")
    return dict(drag=float(np.mean(forces)), frames=frames, times=times)
