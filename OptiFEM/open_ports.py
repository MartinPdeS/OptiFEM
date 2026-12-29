"""Reciprocal modal radiation operators for planar apertures on tetrahedral devices."""

import numpy as np
from .core.arrays import _magnitude
from .space import FunctionSpace
from .maxwell import solve_vector_modes
from .photonics import GuidedPorts


def solve_open_ports(*, volume, wavelength, apertures, exterior_index, padding, pml_thickness, spacing, pml_strength, order):
    """Assemble a low-rank magnetic trace map, retaining complex Lorentz pairings."""
    import shapely
    from scipy.sparse import hstack, bmat, csr_matrix, block_diag
    from scipy.sparse.linalg import splu
    from scipy.constants import c, mu_0

    wavelength, padding, pml_thickness, spacing = [float(_magnitude(x, "m")) for x in (wavelength, padding, pml_thickness, spacing)]
    if not volume.radiation or not len(apertures) or not all(0 < x < np.inf for x in (wavelength, padding, pml_thickness, spacing, exterior_index)) or pml_thickness < 2 * spacing:
        raise ValueError("Require radiation=True, apertures, positive lengths, exterior index and resolved PML")
    wave = 2 * np.pi / wavelength
    impedance = mu_0 * c
    faces = np.sort(volume.mesh.boundary_facets, axis=1)
    xyz = volume.mesh.points[faces]
    i, j = np.triu_indices(3, 1)
    edges = {tuple(pair): k for k, pair in enumerate(volume.edges)}
    dofs = np.array([[edges[tuple(pair)] for pair in f[np.stack((i, j), axis=1)]] for f in faces])
    delta = xyz[:, 1:] - xyz[:, :1]
    normals = np.cross(delta[:, 0], delta[:, 1])
    area = np.linalg.norm(normals, axis=1) / 2
    normals /= 2 * area[:, None]
    tangent = np.linalg.pinv(delta).transpose(0, 2, 1)
    grad = np.concatenate((-tangent.sum(axis=1, keepdims=True), tangent), axis=1)
    side = np.ones(len(faces), bool)
    owners = {tuple(face): idx for idx, face in enumerate(faces)}
    cells = np.full(len(faces), -1)
    for local in range(4):
        for cell, face in enumerate(np.delete(volume.cells, local, axis=1)):
            index = owners.get(tuple(face))
            if index is not None:
                cells[index] = cell
    if np.any(cells < 0):
        raise ValueError("Boundary face without a volume element")
    toward = volume.mesh.points[volume.cells[cells]].mean(axis=1) - xyz[:, 0]
    normals[np.sum(toward * normals, axis=1) > 0] *= -1
    traces = []
    grams = []
    betas = []
    modes = []
    for aperture in apertures:
        ids = np.asarray(aperture["faces"])
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids) or ids.min() < 0 or ids.max() >= len(side) or not side[ids].all() or len(np.unique(ids)) != len(ids):
            raise ValueError("Use disjoint nonempty boundary facet lists")
        side[ids] = False
        normal = normals[ids[0]]
        nodes, local = np.unique(faces[ids].ravel(), return_inverse=True)
        position = volume.mesh.points[nodes] - volume.mesh.points[nodes[0]]
        if not np.allclose(normals[ids], normal, atol=1e-9, rtol=0) or np.max(abs(position @ normal)) > spacing * 1e-7:
            raise ValueError("Aperture must lie in one outward plane")
        u = np.eye(3)[np.argmin(abs(normal))]
        u = u - normal * (u @ normal)
        u /= np.linalg.norm(u)
        frame = np.stack((u, np.cross(normal, u)), axis=1)
        points, triangles, margin = position @ frame, local.reshape(-1, 3), padding + pml_thickness
        # A constrained inner collar preserves concave rims, cutouts and holes.
        # A structured outer ring resolves the transverse absorber independently.
        low, high = points.min(0), points.max(0)
        axes = [np.linspace(x - margin, y + margin, int(np.ceil((y - x + 2 * margin) / spacing)) + 1) for x, y in zip(low, high, strict=True)]
        grid = np.stack(np.meshgrid(*axes), axis=-1)
        first = [np.searchsorted(axis, x - spacing * 0.1) - 1 for axis, x in zip(axes, low, strict=True)]
        last = [np.searchsorted(axis, x + spacing * 0.1, side="right") for axis, x in zip(axes, high, strict=True)]
        a, b = first
        c, d = last
        collar = np.concatenate((grid[b, a:c], grid[b:d, c], grid[d, c:a:-1], grid[d:b:-1, a]))
        region = shapely.Polygon(collar)
        patch = shapely.coverage_union_all(shapely.polygons(points[triangles]))
        if not shapely.is_valid(patch):
            raise ValueError("Invalid planar aperture")
        gap = shapely.difference(region, patch)
        filling = shapely.get_parts(shapely.constrained_delaunay_triangles(gap))
        lookup = {tuple(x): i for i, x in enumerate(points)}
        outer = np.full(grid.shape[:2], -1)
        for y, x in np.ndindex(outer.shape):
            if not (a < x < c and b < y < d):
                outer[y, x] = lookup.setdefault(tuple(grid[y, x]), len(lookup))
        triangulation = [triangles, np.array([[lookup[tuple(x)] for x in tri.exterior.coords[:-1]] for tri in filling])]
        for y, x in np.ndindex(len(axes[1]) - 1, len(axes[0]) - 1):
            if not (a <= x < c and b <= y < d):
                p, q, r, s = outer[y : y + 2, x : x + 2].ravel()
                triangulation.append([[p, q, s], [p, s, r]])
        full = np.array(list(lookup))
        triangulation = np.vstack(triangulation)
        section = FunctionSpace(points=full, cells=triangulation)
        boundary = section.points[section.boundary_facets]
        on_box = (np.isclose(boundary, full.min(0), atol=spacing * 1e-7, rtol=0).all(axis=1) | np.isclose(boundary, full.max(0), atol=spacing * 1e-7, rtol=0).all(axis=1)).any(axis=1)
        if not on_box.all() or not np.isclose(section.measures.sum(), np.prod(np.ptp(full, axis=0)), rtol=1e-10, atol=0):
            raise ValueError("Unresolved aperture rim. Refine the aperture or exterior grid")
        eps = np.full(len(section.cells), exterior_index**2, complex)
        eps[: len(ids)] = volume.port_eps[cells[ids]]
        count = aperture.get("count", 1)
        mode = solve_vector_modes(space=section, wavelength=wavelength, refractive_index=np.sqrt(eps), target_index=aperture["target_index"], count=count, order=order, pml_thickness=pml_thickness, pml_strength=pml_strength).normalized()
        if np.any(mode.effective_indices.imag < -1e-8) or np.any(mode.residuals > 1e-6):
            raise ValueError("Unresolved or amplifying port mode")
        modes.append(mode)
        betas.append(wave * mode.effective_indices)
        w, e, h = mode._integration_fields()
        w = w.reshape(-1, len(section.cells))[:, : len(ids)]
        e = e.reshape(len(w), -1, 3, count)[:, : len(ids), :2]
        h = h.reshape(len(w), -1, 3, count)[:, : len(ids), :2]
        flux = impedance * np.stack((h[:, :, 1], -h[:, :, 0]), axis=2)
        gram = np.einsum("qt,qtim,qtin->mn", w, flux, e)
        if np.linalg.cond(gram) > 1e10:
            raise ValueError("Ill-conditioned modal pairing")
        grams.append(gram)
        # Match the local node order actually used by the transverse solver.
        global_nodes = nodes[section.cells[: len(ids)]]
        order_map = np.argmax(global_nodes[:, :, None] == faces[ids, None, :], axis=1)
        bary = mode._interpolation[:, order_map]
        g = grad[ids] @ frame
        basis = bary[:, :, i, None] * g[None, :, j] - bary[:, :, j, None] * g[None, :, i]
        trace = np.einsum("qt,qtai,qtim->tam", w, basis, flux)
        traces.append(csr_matrix((trace.ravel(), (np.repeat(dofs[ids].ravel(), count), np.tile(np.arange(count), 3 * len(ids)))), shape=(volume.size, count)))

    coupling = hstack(traces, format="csc")
    gram = block_diag(grams, format="csc")
    # Integrate the sidewall tangential mass with a degree-two triangle rule.
    g = grad[side]
    mass = np.zeros((len(g), 3, 3))
    for bary in np.eye(3) * 0.5 + 1 / 6:
        basis = bary[i, None] * g[:, j] - bary[j, None] * g[:, i]
        mass += basis @ basis.transpose(0, 2, 1) / 3
    rows, cols = np.broadcast_arrays(dofs[side, :, None], dofs[side, None, :])
    wall = csr_matrix(((area[side, None, None] * mass).ravel(), (rows.ravel(), cols.ravel())), shape=(volume.size, volume.size))
    interior = volume._assemble(volume.stiffness - wave**2 * volume.mass).to_scipy() - 1j * wave * exterior_index * wall
    operator = bmat([[interior, -1j * wave * coupling], [coupling.T, -gram]], format="csc")
    rhs = np.zeros((operator.shape[0], gram.shape[0]), complex)
    rhs[: volume.size] = -2j * wave * coupling.toarray()
    solution = splu(operator).solve(rhs)
    residual = np.linalg.norm(operator @ solution - rhs, axis=0) / np.linalg.norm(rhs, axis=0)
    if not np.isfinite(residual).all() or residual.max() > 1e-7:
        raise ArithmeticError("Open port solve failed its residual check")
    volume.port_counts = tuple(map(len, betas))
    volume.port_modes = tuple(modes)
    return GuidedPorts(solution[volume.size :] - np.eye(gram.shape[0]), len(betas[0]), np.concatenate(betas), solution[: volume.size], residual)
