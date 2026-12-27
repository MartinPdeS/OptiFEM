"""Small-strain and steady transport tests on conforming assembly meshes."""

import warnings
import numpy as np
from .forms import AffineElements
from ._native import ConvergenceError


def solve_contact(*, space, physics, properties, interfaces, axis, load, slide=0.0):
    """Load opposite planar ends of an initially touching P1 assembly.

    Parameters
    ----------
    space : FunctionSpace
        Shared-node tetrahedra in metres, labelled by component.
    physics : str
        'thermal', 'electrical' or 'mechanical'.
    properties : array_like
        Conductivity per occupied region in ascending label order in W/(m K) or S/m, or pairs (E in Pa, Poisson ratio).
    interfaces : dict
        Sorted zero-based pairs in occupied-region order mapped to specific resistance (m² K/W or
        Ω m²), or 'bonded' / 'frictionless'. Omitted pairs are perfectly joined.
    axis : int
        Loading direction, 0 to 2.
    load : float
        Difference in K or V, or compression in m. The low end is fixed at zero.
    slide : float
        High end translation in m along the next axis for mechanical tests.

    Returns
    -------
    dict
        SI reaction, nodal fields by component and area-averaged interface
        fluxes or normal contact pressures. Frictionless contact uses a lumped
        normal penalty with fixed reference normals and small relative motion.
        Detached parts need independent supports. Requires SciPy.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import MatrixRankWarning, spsolve

    mechanical = physics == "mechanical"
    regions, labels = np.unique(space.cell_labels, return_inverse=True)
    points = space.points
    cells = space.cells
    count = len(regions)
    data = np.asarray(properties, float)
    if physics not in ("mechanical", "thermal", "electrical") or type(axis) is not int or axis not in (0, 1, 2) or not np.isfinite([load, slide]).all():
        raise ValueError("Invalid assembly loading.")
    if points.shape[1] != 3 or data.shape != ((count, 2) if mechanical else (count,)) or not np.isfinite(data).all():
        raise ValueError("Supply physical properties for every 3D component.")
    if mechanical:
        if np.any(data[:, 0] <= 0) or np.any((data[:, 1] <= -1) | (data[:, 1] >= 0.5)):
            raise ValueError("Use positive Young's modulus and -1 < Poisson ratio < 0.5.")
    elif np.any(data <= 0):
        raise ValueError("Each component needs positive conductivity.")

    gradients = AffineElements(space=space).gradients
    nodes, inverse = np.unique((cells + labels[:, None] * len(points)).ravel(), return_inverse=True)
    split = inverse.reshape(cells.shape)
    faces = {}
    ties = []
    jumps = []
    areas = {}
    for cell, vertices in enumerate(cells):
        for opposite in range(4):
            face = tuple(sorted(v for i, v in enumerate(vertices) if i != opposite))
            if face not in faces:
                faces[face] = cell
                continue
            other = faces.pop(face)
            if labels[other] == labels[cell]:
                continue
            first, second = sorted((cell, other), key=labels.__getitem__)
            pair = (int(labels[first]), int(labels[second]))
            law = interfaces.get(pair, "bonded" if mechanical else 0)
            if (mechanical and law not in ("bonded", "frictionless")) or (not mechanical and (not np.isfinite(law) or law < 0)):
                raise ValueError("Invalid contact law or negative interface resistance.")
            a, b, c = points[list(face)]
            normal = np.cross(b - a, c - a)
            area = np.linalg.norm(normal) / 2
            normal /= 2 * area
            if normal @ (points[cells[second]].mean(0) - a) < 0:
                normal *= -1
            areas[pair] = areas.get(pair, 0) + area
            for vertex in face:
                left, right = np.searchsorted(nodes, np.asarray(pair) * len(points) + vertex)
                if law == ("bonded" if mechanical else 0):
                    ties.append((left, right))
                else:
                    stiffness = 1e4 * min(data[list(pair), 0]) / np.sqrt(area) if mechanical else 1 / law
                    jumps.append((pair, left, right, normal, area / 3, stiffness))
    if interfaces.keys() - areas.keys() or not areas:
        raise ValueError("Contact pairs must share conforming triangular faces.")
    links = np.asarray(ties, int).reshape(-1, 2)
    graph = coo_matrix((np.ones(len(links)), links.T), shape=(len(nodes), len(nodes)))
    size, mapping = connected_components(graph, directed=False)
    dimension = 3 if mechanical else 1
    dofs = dimension * mapping[:, None] + np.arange(dimension)
    local = dofs[split].reshape(len(cells), -1)
    dot = gradients @ gradients.transpose(0, 2, 1)
    if mechanical:
        young, poisson = data[labels].T
        mu = young / (2 * (1 + poisson))
        lam = 2 * mu * poisson / (1 - 2 * poisson)
        matrix = np.einsum("t,tia,tjb->tiajb", lam, gradients, gradients)
        matrix += np.einsum("t,tib,tja->tiajb", mu, gradients, gradients)
        matrix += np.einsum("t,tij,ab->tiajb", mu, dot, np.eye(3))
        matrix = matrix.reshape(-1, 12, 12)
    else:
        matrix = data[labels, None, None] * dot
    rows, columns = np.broadcast_arrays(local[:, :, None], local[:, None, :])
    total = dimension * size
    bulk = coo_matrix(((matrix * space.measures[:, None, None]).ravel(), (rows.ravel(), columns.ravel())), shape=(total, total)).tocsr()
    indices, values, weights = [], [], []
    for _, left, right, normal, area, stiffness in jumps:
        direction = normal if mechanical else np.ones(1)
        indices.extend([*dofs[left], *dofs[right]])
        values.extend([*direction, *-direction])
        weights.append(area * stiffness)
    jump = coo_matrix((values, (np.repeat(np.arange(len(jumps)), 2 * dimension), indices)), shape=(len(jumps), total)).tocsr()
    position = points[nodes % len(points), axis]
    tolerance = np.ptp(position) * 1e-8
    low = position <= position.min() + tolerance
    high = position >= position.max() - tolerance
    if min(low.sum(), high.sum()) < 3:
        raise ValueError("Select an axis with planar end supports.")
    # A normal penalty cannot restrain rigid tangential motion. Check each
    # connected bonded group before a nearly singular LU can hide this.
    if mechanical:
        connectivity = coo_matrix((np.ones(rows.size), (rows.ravel(), columns.ravel())), shape=(total, total))
        components, group = connected_components(connectivity, directed=False)
        for index in range(components):
            anchored = (group[dofs[:, 0]] == index) & (low | high)
            anchors = points[nodes[anchored] % len(points)]
            if len(anchors) < 3 or np.linalg.matrix_rank(anchors - anchors[0]) < 2:
                raise ValueError("Each sliding part or bonded group needs an end support. Change the load axis or bond a joint.")
    fixed = np.unique(dofs[low | high])
    free = np.setdiff1d(np.arange(total), fixed)
    solution = np.zeros(total)
    solution[dofs[high, axis if mechanical else 0]] = -load if mechanical else load
    if mechanical:
        solution[dofs[high, (axis + 1) % 3]] = slide
    active = np.ones(len(jumps), bool)
    for iteration in range(40):
        operator = bulk + jump.T @ jump.multiply((active * weights)[:, None])
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            try:
                solution[free] = spsolve(operator[free][:, free], -operator[free][:, fixed] @ solution[fixed])
            except MatrixRankWarning as error:
                raise ValueError("Unrestrained component. Check end supports and bonds.") from error
        if not np.isfinite(solution).all():
            raise ValueError("Ill-conditioned assembly. Check support, material and resistance scales.")
        gap = jump @ solution
        if not mechanical or not len(jumps):
            break
        threshold = max(abs(load), abs(slide)) * 1e-12
        updated = np.where(abs(gap) <= threshold, active, gap > 0)
        if np.array_equal(active, updated):
            break
        active = updated
    else:
        raise ConvergenceError("Contact failed to converge. Check supports and loading.")
    force = operator @ solution
    reaction = force[np.unique(dofs[high, axis if mechanical else 0])].sum()
    flux = {}
    for (pair, *rest), magnitude in zip(jumps, gap * weights):
        flux[pair] = flux.get(pair, 0) + (max(0, magnitude) if mechanical else magnitude) / areas[pair]
    return dict(reaction=float(-reaction if mechanical else reaction), interfaces=flux, values=solution[dofs], regions=nodes // len(points), vertices=nodes % len(points), iterations=iteration + 1)
