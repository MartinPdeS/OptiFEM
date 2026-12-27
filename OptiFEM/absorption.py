"""Conservative one-way coupling of linear optical fields to thermal loads."""

import numpy as np
from .coupling import _locate
from .core.arrays import _numeric, _real


def _rule(d):
    # Positive symmetric rules on barycentric coordinates, normalized to one.
    # Triangle degree four (Dunavant), tetrahedron degree three (Keast).
    orbits = [(0.445948490915965, 0.223381589678011), (0.091576213509771, 0.109951743655322)] if d == 2 else [(0.328054696711427, 0.138527966511862), (0.106952273932931, 0.111472033488138)]
    eye = np.eye(d + 1)
    return (np.vstack([a + (1 - (d + 1) * a) * eye for a, _ in orbits]), np.repeat([w for _, w in orbits], d + 1))


def absorption_load(*, optical, thermal, field, loss, batch_cells=2048):
    """Integrate loss times squared P1 amplitude onto thermal P1 test functions.

    Use a scalar or vector complex nodal field. Supply a nonnegative factor
    per optical cell or a scalar such that loss times squared magnitude gives
    W/m³. Result is a thermal load vector in W (W/m in a 2D section).
    Require matching physical domains and region names. Sampled checks cannot
    certify identical boundaries. Refine the optical grid for finer targets.
    """
    d = optical.points.shape[1]
    if d not in (2, 3) or thermal.points.shape[1] != d or optical.order != 1 or thermal.order != 1:
        raise ValueError("Expected linear simplex spaces of the same dimension.")
    if type(batch_cells) is not int or batch_cells < 1:
        raise ValueError("Use a positive integer batch_cells.")
    f = _numeric(values=field, name="field")
    if f.ndim not in (1, 2) or not f.size or len(f) != len(optical.points):
        raise ValueError("Supply scalar or vector field values at every optical node.")
    f = f.reshape(len(f), -1)
    factors = _real(values=loss, name="loss")
    if factors.shape not in [(), (len(optical.cells),)] or (factors < 0).any():
        raise ValueError("Provide a nonnegative loss factor per cell or a scalar.")
    factors = np.broadcast_to(factors, (len(optical.cells),))
    names = np.array(optical.region_names)
    target = np.array(thermal.region_names)
    volumes = {}
    for mesh in (optical, thermal):
        totals = np.bincount(mesh.cell_labels, weights=mesh.measures)
        volumes[mesh] = {mesh.region_names[i]: v for i, v in enumerate(totals) if v}
    if volumes[optical].keys() != volumes[thermal].keys() or any(not np.isclose(v, volumes[thermal][k], rtol=1e-8, atol=0) for k, v in volumes[optical].items()):
        raise ValueError("The region names and measures must match on both meshes.")
    bary, weights = _rule(d)
    rhs = np.zeros(len(thermal.points))
    for first in range(0, len(optical.cells), batch_cells):
        block = slice(first, first + batch_cells)
        cells = optical.cells[block]
        x = (bary @ optical.points[cells]).reshape(-1, d)
        ids, test = _locate(source=thermal, points=x)
        if np.any(target[thermal.cell_labels[ids]].reshape(len(cells), -1) != names[optical.cell_labels[block], None]):
            raise ValueError("Physical region mismatch at an optical integration point.")
        # Clip roundoff on shared faces and restore partition of unity.
        np.maximum(test, 0, out=test)
        test /= test.sum(axis=1, keepdims=True)
        intensity = np.sum(np.abs(bary @ f[cells]) ** 2, axis=-1)
        power = intensity * weights * (factors[block] * optical.measures[block])[:, None]
        np.add.at(rhs, thermal.cells[ids], test * power.reshape(-1, 1))
    if not np.isfinite(rhs).all():
        raise ValueError("Nonfinite thermal load. Check field and loss scales.")
    return rhs
