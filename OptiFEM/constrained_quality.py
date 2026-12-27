"""Conservative acceptance checks for linear mesh optimization."""

from numbers import Integral

import numpy as np

from .mesh_checks import _facets, validate_mesh


def _constraints(mesh):
    cells, labels = mesh.cells, mesh.cell_labels
    faces, order, starts, counts, pairs = _facets(cells)
    external = faces[counts == 1]
    wall = labels[order[starts[counts == 1]] // cells.shape[1]]
    materials = np.sort(labels[pairs], axis=1)
    different = materials[:, 0] != materials[:, 1]
    interface = faces[counts == 2][different]
    fixed = np.unique(np.concatenate([external, interface]))
    return external, wall, interface, materials[different], mesh.points[fixed]


def optimize_constrained(*, mesh, max_cells, passes=1, intersections=False):
    """Accept smoothing and flips only if constraints and quality checks pass.

    Inputs must be positively oriented linear meshes. Each accepted pass
    preserves the exact exterior and material facets and coordinates.
    Interior selections and ancestry are not tracked. Rebuild cell data.
    The limit applies to the returned space. Trials allocate separately.
    Set intersections=True for exact global checks on small meshes.
    """
    if any(isinstance(i, bool) or not isinstance(i, Integral) or i < 1 for i in (max_cells, passes)) or max_cells < len(mesh.cells):
        raise ValueError("Expected positive integral passes and max_cells covering the input.")
    report = validate_mesh(points=mesh.points, cells=mesh.cells, require_positive=True, intersections=intersections)
    fixed = _constraints(mesh)
    quality = mesh.quality_report()
    for _ in range(passes):
        trial = mesh.optimized(passes=1)
        if len(trial.cells) > max_cells or trial.region_names != mesh.region_names:
            break
        after = trial.quality_report()
        if after["poor"] > quality["poor"] or after["minimum"] < quality["minimum"] or after["percentile_1"] < quality["percentile_1"]:
            break
        if not all(np.array_equal(a, b) for a, b in zip(fixed, _constraints(trial), strict=True)):
            break
        validate_mesh(points=trial.points, cells=trial.cells, require_positive=True, intersections=intersections, expected_measure=report["measure"])
        quality, mesh = after, trial
    return mesh
