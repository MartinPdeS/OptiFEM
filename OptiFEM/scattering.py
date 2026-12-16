"""Plane-wave scattering on tetrahedra with Cartesian complex stretching."""

from dataclasses import dataclass
from itertools import combinations
import numpy as np
from .space import FunctionSpace


@dataclass(frozen=True)
class FreeSpaceResult:
    """Unit-amplitude scattering solution with exp(-iωt) time convention.

    Attributes
    ----------
    incident, scattered : ndarray
        Complex centroid electric fields (cells, 3) in V/m. Only physical
        cells have a direct physical interpretation.
    directions, amplitude : ndarray
        Observation unit vectors and complex transverse far amplitudes (N, 3)
        in meters, multiplying exp(ikr)/r relative to incident amplitude.
    weights : ndarray
        Solid angle quadrature weights (N,) in steradians.
    scattering, absorption, extinction : float
        Integrated radiation, material loss and optical theorem areas in m².
    unknowns, residual : int, float
        Free degrees of freedom and relative linear system residual.
    """

    incident: np.ndarray
    scattered: np.ndarray
    directions: np.ndarray
    amplitude: np.ndarray
    weights: np.ndarray
    scattering: float
    absorption: float
    extinction: float
    unknowns: int
    residual: float


def solve_scattering_3d(
    *,
    mesh: FunctionSpace,
    wavelength: float,
    permittivity,
    pml_depth,
    background_index: float = 1.0,
    direction=(1, 0, 0),
    polarization=(0, 1, 0),
    ellipticity: float = 0.0,
    order: int = 1,
    local_order: bool = False,
    angular_order: int = 16,
) -> FreeSpaceResult:
    """Solve nonmagnetic plane-wave scattering with first-family Nédélec elements.

    Parameters
    ----------
    mesh : FunctionSpace
        Filled Cartesian box of tetrahedra in meters including six PMLs.
    wavelength : float
        Vacuum wavelength in meters.
    permittivity : array_like
        Passive relative permittivity per cell, including background in PML.
    pml_depth : float or array_like
        Positive shell thickness on both ends of each axis in meters.
    background_index : float
        Positive, real exterior refractive index.
    direction, polarization : array_like
        Real propagation and electric vectors (3,). The transverse projection
        of polarization is normalized to 1 V/m.
    ellipticity : float
        Ellipticity angle χ in degrees, from −45 to +45. The normalized
        phasor is cos(χ) e + i sin(χ) (d × e), for direction d and
        transverse reference vector e. Zero is linear and ±45 is circular.
    order : int
        1 (six local functions) or 2 (twenty local functions).
    local_order : bool
        For order 2, enrich only edges and faces of contrast cells. Shared
        functions extend to neighbors to maintain tangential continuity.
    angular_order : int
        Gauss nodes in cosine of scattering angle. Twice as many azimuths.

    Returns
    -------
    FreeSpaceResult
        Centroid fields, far field and independent energy diagnostics.
        Refine mesh, shell and angular quadrature to check convergence.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    if order not in (1, 2) or not isinstance(angular_order, int) or angular_order < 2:
        raise ValueError("Choose order 1 or 2 and at least two angular nodes.")
    if not (0 < wavelength < np.inf and 0 < background_index < np.inf):
        raise ValueError("Expected positive finite wavelength and background index.")
    propagation = np.array(direction, dtype=float)
    electric = np.array(polarization, dtype=float)
    for vector in (propagation, electric):
        if vector.shape != (3,) or not np.isfinite(vector).all() or not np.linalg.norm(vector):
            raise ValueError("Expected finite nonzero Cartesian vectors.")
        vector /= np.linalg.norm(vector)
    electric -= propagation * (electric @ propagation)
    if np.linalg.norm(electric) < 1e-10:
        raise ValueError("Polarization cannot be parallel to propagation.")
    electric /= np.linalg.norm(electric)
    if not -45 <= ellipticity <= 45:
        raise ValueError("Ellipticity must be between −45° and +45°.")
    transverse = electric
    perpendicular = np.cross(propagation, transverse)
    if ellipticity:
        angle = np.deg2rad(ellipticity)
        electric = np.cos(angle) * transverse + 1j * np.sin(angle) * perpendicular
    vacuum = 2 * np.pi / wavelength
    wave = vacuum * background_index
    points = mesh.points
    cells = np.sort(mesh.cells, axis=1)
    if cells.shape[1] != 4 or points.shape[1] != 3:
        raise ValueError("Use a tetrahedral box mesh.")
    epsilon = np.broadcast_to(np.asarray(permittivity, complex), (len(cells),))
    if not np.isfinite(epsilon).all() or (epsilon.imag < 0).any():
        raise ValueError("Use passive finite permittivity.")
    contrast = epsilon - background_index**2
    active = contrast != 0
    lower, upper = points.min(0), points.max(0)
    depth = np.broadcast_to(np.asarray(pml_depth, float), (3,))
    if not np.all((depth > 0) & (2 * depth < upper - lower)):
        raise ValueError("Leave a physical domain inside all six absorbing layers.")
    distance = np.minimum(points - lower, upper - points)
    if np.any(distance[cells[active]] < depth * (1 - 1e-9)):
        raise ValueError("Keep the scatterer outside the PML.")
    vertices = points[cells]
    centers = vertices.mean(1)
    fraction = np.maximum(0, 1 - np.minimum(centers - lower, upper - centers) / depth)
    stretch = 1 + 12j * fraction**2 / (wave * depth)
    metric = stretch.prod(1)[:, None] / stretch**2
    gradients = np.linalg.inv(vertices[:, 1:] - vertices[:, :1]).transpose(0, 2, 1)
    gradients = np.concatenate((-gradients.sum(1, keepdims=True), gradients), axis=1)
    # Sorting globally gives every shared edge and face the same orientation.
    edges = list(combinations(range(4), 2))
    faces = list(combinations(range(4), 3))
    pairs = edges if order == 1 else [edge for edge in edges for _ in edge]
    factors = [node for edge in edges for node in edge]
    if order == 2:
        for a, b, c in faces:
            pairs.extend([(b, c), (a, c)])
            factors.extend([a, b])
    wall = np.concatenate((points - lower, upper - points), axis=1) < np.tile(upper - lower, 2) * 1e-11
    blocks = []
    count = 0
    for entities in [edges] if order == 1 else [edges, faces]:
        unique, inverse = np.unique(cells[:, entities].reshape(-1, len(entities[0])), axis=0, return_inverse=True)
        interior = ~wall[unique].all(1).any(1)
        numbering = np.full((len(unique), order), -1)
        enabled = np.repeat(interior[:, None], order, axis=1)
        if order == 2 and local_order:
            enriched = np.zeros(len(unique), bool)
            enriched[inverse.reshape(len(cells), -1)[active]] = True
            enabled[:, 1 if entities is edges else 0 :] &= enriched[:, None]
        numbering[enabled] = count + np.arange(enabled.sum())
        count += int(enabled.sum())
        blocks.append(numbering[inverse].reshape(len(cells), -1))
    dofs = np.hstack(blocks)
    if not count:
        raise ValueError("Refine the mesh to provide interior unknowns.")
    # Symmetric degree-four tetrahedron rule, normalized to unit volume.
    barycentric = np.full((11, 4), 0.25)
    barycentric[1:5] = (1 + 10 * np.eye(4)) / 14
    barycentric[5:] = 0.25 - np.sqrt(5 / 224)
    for row, edge in zip(barycentric[5:], edges):
        row[list(edge)] = 0.25 + np.sqrt(5 / 224)
    weights = np.repeat([-0.07893333333333334, 0.04573333333333333, 0.14933333333333335], [1, 4, 6])
    first, second = np.array(pairs).T

    def basis(*, indices, coordinates):
        """Evaluate oriented basis functions and curls on a batch of cells."""
        grad = gradients[indices]
        left, right = grad[:, first], grad[:, second]
        whitney = coordinates[:, first, None] * right[:, None] - coordinates[:, second, None] * left[:, None]
        curl = 2 * np.cross(left, right)[:, None]
        if order == 1:
            return whitney, curl
        # Keep Whitney functions on every edge, adding the odd linear
        # edge moment and two independent tangential bubbles per face.
        factor = coordinates[:, factors, None]
        derivative = grad[:, None, factors]
        factor[:, 1:12:2] -= factor[:, :12:2]
        derivative[:, :, 1:12:2] -= derivative[:, :, :12:2]
        factor[:, :12:2] = 1
        derivative[:, :, :12:2] = 0
        return factor * whitney, factor * curl + np.cross(derivative, whitney)

    incident = np.exp(1j * wave * (centers @ propagation))[:, None] * electric
    solution = np.zeros(count + 1, complex)
    residual = 0.0
    measures = mesh.measures
    if active.any():
        matrix = None
        rhs = np.zeros(count + 1, complex)
        for start in range(0, len(cells), 512):
            batch = slice(start, start + 512)
            mapping = dofs[batch]
            values, curls = basis(indices=batch, coordinates=barycentric)
            mass = np.einsum("cqia,cqja,q,ca->cij", values, values, weights, metric[batch], optimize=True)
            stiffness = np.einsum("cqia,cqja,q,ca->cij", curls, curls, weights if order == 2 else np.ones(1), 1 / metric[batch], optimize=True)
            local = (stiffness - vacuum**2 * epsilon[batch, None, None] * mass) * measures[batch, None, None]
            rows, columns = np.broadcast_arrays(mapping[:, :, None], mapping[:, None, :])
            keep = (rows >= 0) & (columns >= 0)
            block = coo_matrix((local[keep], (rows[keep], columns[keep])), shape=(count, count)).tocsc()
            matrix = block if matrix is None else matrix + block
            phase = np.exp(1j * wave * ((vertices[batch] @ propagation) @ barycentric.T))
            force = np.einsum("cqi,cq,q->ci", values @ electric, phase, weights)
            np.add.at(rhs, mapping, force * (vacuum**2 * measures[batch] * contrast[batch])[:, None])
        solution[:-1] = spsolve(matrix, rhs[:-1], permc_spec="MMD_AT_PLUS_A")
        residual = float(np.linalg.norm(matrix @ solution[:-1] - rhs[:-1]) / max(np.linalg.norm(rhs[:-1]), 1e-300))
        if not np.isfinite(residual):
            raise ValueError("Singular scattering system.")
    scattered = np.einsum("cia,ci->ca", basis(indices=slice(None), coordinates=barycentric[:1])[0][:, 0], solution[dofs])
    cosine, polar_weights = np.polynomial.legendre.leggauss(angular_order)
    azimuth = np.arange(2 * angular_order) * np.pi / angular_order
    radial = np.outer(np.cos(azimuth), transverse) + np.outer(np.sin(azimuth), perpendicular)
    directions = (cosine[:, None, None] * propagation + np.sqrt(1 - cosine**2)[:, None, None] * radial).reshape(-1, 3)
    solid_angles = np.repeat(polar_weights, len(azimuth)) * np.pi / angular_order
    # Fourier transform of equivalent polarization currents, including forward direction.
    observation = np.vstack((directions, propagation))
    amplitude = np.zeros_like(observation, dtype=complex)
    absorption = 0.0
    selected = np.flatnonzero(active)
    for start in range(0, len(selected), 128):
        indices = selected[start : start + 128]
        locations = barycentric @ vertices[indices]
        values, _ = basis(indices=indices, coordinates=barycentric)
        total = np.einsum("cqia,ci->cqa", values, solution[dofs[indices]])
        total += np.exp(1j * wave * (locations @ propagation))[:, :, None] * electric
        volume = measures[indices, None] * weights
        absorption += vacuum / background_index * np.sum(volume * epsilon[indices, None].imag * np.sum(abs(total) ** 2, axis=2))
        source = (volume * contrast[indices, None])[:, :, None] * total
        amplitude += np.exp(-1j * wave * (observation @ locations.reshape(-1, 3).T)) @ source.reshape(-1, 3)
    amplitude -= observation * (observation * amplitude).sum(1, keepdims=True)
    amplitude *= vacuum**2 / (4 * np.pi)
    extinction = 4 * np.pi / wave * np.vdot(electric, amplitude[-1]).imag
    scattering = solid_angles @ np.sum(abs(amplitude[:-1]) ** 2, axis=1)
    return FreeSpaceResult(incident, scattered, directions, amplitude[:-1], solid_angles, float(scattering), float(absorption), float(extinction), count, residual)
