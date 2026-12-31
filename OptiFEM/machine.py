"""Steady current-driven windings on a linear, axially invariant cross section."""

import numpy as np

from .mechanics import ElasticSolid
from .mixed import ConstrainedSystem
from .potential import magnetostatic_2d
from .space import FunctionSpace
from .swept_mesh import sweep_section


def winding_response(*, space, permeability, current_density, conductivity, thermal, copper_slope, length, support=None, progress=None):
    """Solve magnetic loading and temperature-dependent copper losses in SI units.

    Use cell arrays on a triangular mesh, conductivity at the cooled outer
    boundary temperature, and a linear resistivity slope in inverse kelvin.
    Optional support properties describe an extruded, bonded elastic subset
    fixed at its rear plane. The modal solve uses the unstressed stiffness.
    No induction, rotor motion, iron losses or magnetic saturation.
    """
    if not 0 < length < np.inf or not 0 <= copper_slope < np.inf:
        raise ValueError("Check stack length and resistivity slope.")
    j, sigma, k = (np.broadcast_to(np.asarray(x, dtype=float), (len(space.cells),)) for x in (current_density, conductivity, thermal))
    if not np.isfinite([j, sigma, k]).all() or np.any(sigma <= 0) or np.any(k <= 0):
        raise ValueError("Expected finite sources and positive conductivities.")
    potential, flux = magnetostatic_2d(space=space, permeability=permeability, current_density=j)
    force = j[:, None] * np.column_stack((-flux[:, 1], flux[:, 0]))
    nodes = np.unique(space.boundary_facets)
    heat = ConstrainedSystem(matrix=space.stiffness(coefficient=k), dofs=nodes)
    ambient_loss = j**2 / sigma
    rise = np.zeros(len(space.points))
    for iteration in range(1, 81):
        loss = ambient_loss * (1 + copper_slope * rise[space.cells].mean(axis=1))
        if not np.isfinite(loss).all() or np.any(loss < 0):
            raise ValueError("Invalid resistivity in thermal feedback.")
        rhs = space.integral_weights(coefficient=loss)
        state = heat.solve(rhs=rhs)
        error = np.max(np.abs(state.values - rise)) / max(1, np.max(np.abs(state.values)))
        rise = state.values
        if error < 1e-8:
            break
    else:
        raise ValueError("Thermal feedback did not converge. Reduce current or increase cooling.")
    result = dict(potential=potential, flux=flux, force=force, rise=rise, loss=loss, watts=length * (space.measures @ loss), iterations=iteration, change=error)
    if support is None:
        return result
    if progress:
        progress(stage="Sweeping the stator and solving its clamped modes")
    result.update(swept_structure(space=space, length=length, rise=rise, force=force, support=support))
    return result


def swept_structure(*, space, length, rise, force, support):
    """Transfer temperature and force to an extruded, rear-clamped subset."""
    selected = np.flatnonzero(support["cells"])
    if not len(selected):
        raise ValueError("Select solid elements for the mechanical analysis.")
    indices, cells = np.unique(space.cells[selected].ravel(), return_inverse=True)
    planar = FunctionSpace(points=space.points[indices], cells=cells.reshape(-1, 3))
    sweep = sweep_section(section=planar, planes=np.linspace(0, length, 3), max_cells=36000)
    parent = selected[sweep.triangles]
    solid = ElasticSolid(space=sweep.space, young=support["young"], poisson=support["poisson"], clamp="z_min")
    static = solid.solve(temperature_change=rise[space.cells[parent]].mean(axis=1), expansion=support["expansion"], body_force=np.column_stack((force[parent], np.zeros(len(parent)))))
    frequencies, _ = solid.modes(density=support["density"], count=2)
    stress = np.zeros(len(space.cells))
    np.maximum.at(stress, parent, static.von_mises)
    return dict(stress=stress, frequencies=frequencies, travel=np.max(np.linalg.norm(static.displacement, axis=1)))
