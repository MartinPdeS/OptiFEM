"""Driven acoustic pressure and two-dimensional magnetostatics in SI units."""

import numpy as np
from .forms import AffineElements
from .mixed import ConstrainedSystem
from .space import FunctionSpace
from .core.arrays import _real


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
    if not np.all(np.isfinite([frequency, speed, loss, pressure])) or frequency <= 0 or speed <= 0 or loss < 0:
        raise ValueError("Require finite pressure, positive frequency and speed, and nonnegative loss")
    nodes = np.unique(space.boundary_facets[space.face_indices(name=drive)])
    if not len(nodes):
        raise ValueError("Drive plane has no facets")
    k2 = (2 * np.pi * frequency / speed) ** 2 * (1 + 1j * loss)
    operator = space.stiffness() - space.mass() * k2
    system = ConstrainedSystem(matrix=operator, dofs=nodes, values=complex(pressure))
    return system.solve(rhs=np.zeros(len(space.points), complex)).values


def magnetostatic_2d(*, space: FunctionSpace, permeability, current_density, grounded=None):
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
