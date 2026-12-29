"""Driven acoustic pressure and two-dimensional magnetostatics in SI units."""

import numpy as np
from .forms import AffineElements
from .mixed import ConstrainedSystem
from .space import FunctionSpace
from .core.arrays import _magnitude, _real
from ._native import ConvergenceError


def acoustic_pressure(*, space: FunctionSpace, frequency: float, speed: float, drive: str, pressure: complex = 1, loss: float = 0) -> np.ndarray:
    """Solve the homogeneous acoustic Helmholtz equation with rigid undriven walls.

    Parameters
    ----------
    space : FunctionSpace
        Triangle or tetrahedron mesh in metres.
    frequency, speed : float
        Frequency in Hz and uniform sound speed in m/s.
    drive : str
        Plane with imposed pressure, for example x_min.
    pressure : complex
        Prescribed amplitude in Pa.
    loss : float
        Nonnegative imaginary fraction of squared wavenumber for exp(-iωt).
        Avoid lossless cavity poles.

    Returns
    -------
    ndarray
        Complex nodal pressure in Pa.
    """
    frequency = _magnitude(frequency, "Hz")
    speed = _magnitude(speed, "m/s")
    pressure = _magnitude(pressure, "Pa")
    loss = _magnitude(loss, "dimensionless")
    if not np.all(np.isfinite([frequency, speed, loss, pressure])) or frequency <= 0 or speed <= 0 or loss < 0:
        raise ValueError("Require finite pressure, positive frequency and speed, and nonnegative loss")
    nodes = np.unique(space.boundary_facets[space.face_indices(name=drive)])
    if not len(nodes):
        raise ValueError("Drive plane has no facets")
    k2 = (2 * np.pi * frequency / speed) ** 2 * (1 + 1j * loss)
    operator = space.stiffness() - space.mass() * k2
    system = ConstrainedSystem(matrix=operator, dofs=nodes, values=complex(pressure))
    return system.solve(rhs=np.zeros(len(space.points), complex)).values


def magnetostatic_2d(*, space: FunctionSpace, permeability, current_density, grounded=None) -> tuple[np.ndarray, np.ndarray]:
    """Solve for axial magnetic vector potential in a z-invariant cross section.

    Parameters
    ----------
    space : FunctionSpace
        Linear triangles in metres.
    permeability, current_density : array_like
        Positive permeability (H/m) and axial current (A/m²), scalar or per triangle.
    grounded : sequence of str, optional
        Planes with zero potential. Defaults to the entire boundary.
        Unspecified faces have zero normal derivative.

    Returns
    -------
    tuple
        Nodal axial potential (T m) and cell flux density (T) with shape (cells,2).
    """
    permeability = _magnitude(permeability, "H/m")
    current_density = _magnitude(current_density, "A/m**2")
    if space.points.shape[1] != 2 or space.cells.shape[1] != 3:
        raise ValueError("Expected linear triangles")
    mu = np.broadcast_to(_real(values=permeability, name="permeability"), (len(space.cells),))
    source = np.broadcast_to(_real(values=current_density, name="current_density"), mu.shape)
    if np.any(mu <= 0):
        raise ValueError("Permeability must be positive")
    faces = space.boundary_facets
    if grounded is not None:
        if not grounded:
            raise ValueError("Select a magnetic reference")
        faces = faces[np.concatenate([space.face_indices(name=name) for name in grounded])]
    if not len(faces):
        raise ValueError("Select a magnetic reference")
    system = ConstrainedSystem(matrix=space.stiffness(coefficient=1 / mu), dofs=np.unique(faces))
    potential = system.solve(rhs=space.integral_weights(coefficient=source)).values
    gradient = AffineElements(space=space).gradient(values=potential)
    return potential, np.column_stack((gradient[:, 1], -gradient[:, 0]))


def acoustic_resonance(*, space, speed, target, tolerance=1e-8, iterations=80) -> tuple[float, np.ndarray, float]:
    """Find a nearby rigid-wall acoustic resonance by shifted inverse iteration.

    Parameters
    ----------
    space : FunctionSpace
        Connected triangular or tetrahedral cavity in metres.
    speed : float
        Homogeneous sound speed in m/s.
    target : float
        Positive shift in Hz, away from exact discrete eigenvalues.
    tolerance : float
        Relative algebraic residual threshold.
    iterations : int
        Upper bound on inverse iterations using a single sparse factor.

    Returns
    -------
    tuple
        Frequency in Hz, real pressure mode normalized to unit peak
        magnitude, and relative residual. A repeated eigenspace can yield
        any linear combination. Check mesh convergence independently.
    """
    speed = _magnitude(speed, "m/s")
    target = _magnitude(target, "Hz")
    if not (0 < speed < np.inf and 0 < target < np.inf and 0 < tolerance < 1 and type(iterations) is int and iterations > 0):
        raise ValueError("Check shift, sound speed and iteration controls")
    stiffness = space.stiffness()
    mass = space.mass()
    factor = (stiffness - mass * (2 * np.pi * target / speed) ** 2).factorize()
    ones = np.ones(len(space.points))
    weights = mass @ ones
    values = np.random.default_rng(42).standard_normal(len(ones))
    for _ in range(iterations):
        values = factor.solve(rhs=mass @ values)
        values -= weights @ values / weights.sum()
        values /= np.max(abs(values))
        stiff = stiffness @ values
        inertia = mass @ values
        eigenvalue = (values @ stiff) / (values @ inertia)
        residual = np.linalg.norm(stiff - eigenvalue * inertia) / np.linalg.norm(stiff)
        if eigenvalue > 0 and residual < tolerance:
            return float(speed * np.sqrt(eigenvalue) / (2 * np.pi)), values, float(residual)
    raise ConvergenceError("Acoustic inverse iteration did not converge. Change the shift or increase iterations.")
