"""Plane-wave scattering on tetrahedra with Cartesian complex stretching."""

from dataclasses import dataclass
from itertools import combinations
import numpy as np
from .space import FunctionSpace
from .core.arrays import _magnitude, _workers, _numeric, _real
from ._edge_system import assemble_elements, solve_edges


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
    cell_absorption : ndarray
        Integrated absorption cross section per tetrahedron (T,) in m².
        Multiply by incident irradiance in W/m² for power in W per cell.
    unknowns, residual : int, float
        Free degrees of freedom and relative linear system residual.
    samples : ndarray or None
        Optional scattered phasors (T, 10, 3) in V/m at the four mesh
        vertices then six edge midpoints in lexicographic local order.
    solver, iterations : str, int
        Solver used and GMRES inner step count, including any fallback.
    residual_history : tuple of float
        Initial and recomputed relative residuals after each restart or solve.
    direction, background_index : tuple of float, float
        Incident unit vector and real refractive index of the host.
    particle_forces : dict or None
        Per-label force in N at unit incident irradiance in W/m².
    wavelength, angular_extinction : float or None
        Vacuum wavelength in metres and helicity-weighted extinction in m².
    """

    incident: np.ndarray
    scattered: np.ndarray
    directions: np.ndarray
    amplitude: np.ndarray
    weights: np.ndarray
    scattering: float
    absorption: float
    cell_absorption: np.ndarray
    extinction: float
    unknowns: int
    residual: float
    samples: np.ndarray | None = None
    solver: str = "direct"
    iterations: int = 0
    residual_history: tuple[float, ...] = ()
    direction: tuple[float, float, float] = (1, 0, 0)
    background_index: float = 1.0
    wavelength: float | None = None
    angular_extinction: float | None = None
    particle_forces: dict | None = None

    def axial_torque(self, *, irradiance: float) -> float:
        """Compute total torque along the incoming beam through the origin.

        Parameters
        ----------
        irradiance : float
            Time-averaged incident intensity in W/m².

        Returns
        -------
        float
            Torque in N m, positive by the right-hand rule. Increase
            angular_order until the outgoing azimuthal spectrum is resolved.
        """
        irradiance = _magnitude(irradiance, "W/m**2")
        if not 0 <= irradiance < np.inf:
            raise ValueError("Expected finite nonnegative irradiance in W/m².")
        if self.angular_extinction is None or self.wavelength is None:
            raise ValueError("Axial torque requires angular extinction from a scattering solve.")
        order = int(np.sqrt(len(self.weights) // 2))
        if order < 2 or 2 * order**2 != len(self.weights):
            raise ValueError("Expected a complete polar and azimuthal quadrature.")
        # In a co-rotating basis each Fourier harmonic already includes spin.
        azimuthal = np.cross(self.direction, self.directions)
        azimuthal /= np.linalg.norm(azimuthal, axis=1, keepdims=True)
        polar = np.cross(azimuthal, self.directions)
        components = np.stack([np.sum(self.amplitude * axis, axis=1) for axis in (polar, azimuthal)], axis=-1)
        spectrum = np.fft.fft(components.reshape(order, 2 * order, 2), axis=1, norm="ortho")
        modes = np.fft.fftfreq(2 * order, d=1 / (2 * order))
        modes[order] = 0  # The Nyquist component has no unambiguous sign.
        scattered = self.weights[:: 2 * order] @ np.sum(abs(spectrum) ** 2, axis=2) @ modes
        return float((self.angular_extinction - scattered) * irradiance * self.wavelength / (2 * np.pi * 299792458.0))

    def radiation_force(self, *, irradiance: float) -> np.ndarray:
        """Integrate plane-wave momentum transfer over the entire scatterer.

        Parameters
        ----------
        irradiance : float
            Time-averaged incident intensity in W/m².

        Returns
        -------
        ndarray
            Cartesian force (3,) in N using canonical momentum in a lossless
            host. Check extinction against scattering plus absorption and
            refine angular quadrature before interpreting small components.
        """
        irradiance = _magnitude(irradiance, "W/m**2")
        if not 0 <= irradiance < np.inf:
            raise ValueError("Expected finite nonnegative irradiance in W/m².")
        angular_power = self.weights * np.sum(abs(self.amplitude) ** 2, axis=1)
        transfer = self.extinction * np.asarray(self.direction) - angular_power @ self.directions
        return transfer * (self.background_index * irradiance / 299792458.0)


def polarization_far_field(*, locations, moments, directions, wavelength, background_index=1.0) -> np.ndarray:
    """Transform integrated polarization samples to outgoing electric amplitudes.

    Parameters
    ----------
    locations : array_like, shape (N, 3)
        Quadrature coordinates in metres.
    moments : array_like, shape (N, 3)
        Volume-weighted relative permittivity contrast times the total
        electric field, normalized to the incident field (m³).
    directions : array_like, shape (M, 3)
        Unit observation vectors in a uniform lossless exterior.
    wavelength, background_index : float
        Vacuum wavelength in metres and exterior refractive index.

    Returns
    -------
    ndarray
        Complex transverse amplitudes (M, 3) in metres multiplying exp(ikr)/r.
    """
    locations = _magnitude(locations, "m")
    wavelength = _magnitude(wavelength, "m")
    background_index = _magnitude(background_index, "dimensionless")
    sites = _real(values=locations, name="locations")
    rays = _real(values=directions, name="directions")
    source = _numeric(values=moments, name="moments")
    if sites.ndim != 2 or sites.shape[1] != 3 or source.shape != sites.shape or rays.ndim != 2 or rays.shape[1] != 3 or not np.allclose(np.linalg.norm(rays, axis=1), 1, atol=1e-10, rtol=0):
        raise ValueError("Check moment coordinates and unit observation directions")
    if not (0 < wavelength < np.inf and 0 < background_index < np.inf):
        raise ValueError("Expected positive wavelength and background index")
    vacuum = 2 * np.pi / wavelength
    field = _radiation_sum(sites=sites, source=source, rays=rays, wave=vacuum * background_index)
    return (field - rays * (rays * field).sum(axis=1, keepdims=True)) * vacuum**2 / (4 * np.pi)


def _radiation_sum(*, sites, source, rays, wave):
    """Bound the temporary Fourier phase array for dense angular grids."""
    field = np.zeros(rays.shape, complex)
    batch = max(1, 1000000 // max(1, len(rays)))
    for start in range(0, len(sites), batch):
        part = slice(start, start + batch)
        field += np.exp(-1j * wave * (rays @ sites[part].T)) @ source[part]
    return field


def _scattering_dofs(*, points, cells, active, order, local_order):
    """Number free Maxwell unknowns identically for preflight and solution.

    Parameters
    ----------
    points, cells : ndarray
        Coordinates in meters (N, 3) and sorted tetrahedron indices (T, 4).
    active : ndarray
        Contrast mask (T,) for local enrichment.
    order, local_order : int, bool
        Polynomial order and whether to restrict enrichment.

    Returns
    -------
    tuple
        Local-to-global index array with -1 for constrained entries and
        the number of free unknowns.
    """
    lower, upper = points.min(0), points.max(0)
    edges = list(combinations(range(4), 2))
    faces = list(combinations(range(4), 3))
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
    return dofs, count


def _incident_basis(*, direction, polarization, ellipticity):
    """Normalize Cartesian inputs and construct the elliptic phasor from the tilt in degrees."""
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
    return propagation, electric, transverse, perpendicular


def solve_scattering_3d(
    *,
    mesh: FunctionSpace,
    workers: int = 1,
    solver: str = "auto",
    rtol: float = 1e-8,
    max_iterations: int = 2400,
    restart: int = 140,
    wavelength: float,
    permittivity,
    pml_depth,
    background_index: float = 1.0,
    direction=(1, 0, 0),
    polarization=(0, 1, 0),
    ellipticity: float = 0.0,
    order: int = 1,
    local_order: bool = False,
    reconstruct: bool = False,
    angular_order: int = 16,
    particles=None,
) -> FreeSpaceResult:
    """Solve nonmagnetic plane-wave scattering with first-family Nédélec elements.

    Parameters
    ----------
    mesh : FunctionSpace
        Filled Cartesian box of tetrahedra in meters including six PMLs.
    workers : int
        Maximum native assembly and sparse product threads, from 1 to 64.
    solver : str
        "auxiliary" uses optional SciPy for first-order edge GMRES with
        nodal gradient and vector corrections. Other choices follow.
        "direct" for sparse LU, "iterative" for vertex-patch GMRES,
        "matrix_free" for element-by-element GMRES,
        "fgmres" for flexible two-sweep preconditioning or
        "auto" uses flexible GMRES for 4096–15999 first-order unknowns.
        Otherwise it uses LU below 10000 and GMRES for larger systems.
    rtol : float
        Required relative linear residual, independent of mesh error.
    max_iterations : int
        Maximum GMRES inner iterations.
    restart : int
        Maximum Arnoldi basis size per cycle. Flexible GMRES also stores
        the preconditioned directions.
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
    particles : array_like, optional
        Integer labels per tetrahedron. Zero denotes the host. All contrast
        cells must be labeled. Forces use the cycle-averaged Maxwell stress
        in the adjacent host layer at 1 W/m². Require disjoint vertex sets
        and at least one full host layer before the PML. Refine separately
        for force accuracy and compare the sum to far-field momentum.
    ellipticity : float
        Ellipticity angle χ in degrees, from −45 to +45. The normalized
        phasor is cos(χ) e + i sin(χ) (d × e), for direction d and
        transverse reference vector e. Zero is linear and ±45 is circular.
    order : int
        1 (six local functions) or 2 (twenty local functions).
    local_order : bool
        For order 2, enrich only edges and faces of contrast cells. Shared
        functions extend to neighbors to maintain tangential continuity.
    reconstruct : bool
        Retain element-local samples for quadratic field reconstruction.
    angular_order : int
        Gauss nodes in cosine of scattering angle. Twice as many azimuths.

    Returns
    -------
    FreeSpaceResult
        Centroid fields, far field and independent energy diagnostics.
        Refine mesh, shell and angular quadrature to check convergence.
    """
    wavelength = _magnitude(wavelength, "m")
    permittivity = _magnitude(permittivity, "dimensionless")
    pml_depth = _magnitude(pml_depth, "m")
    background_index = _magnitude(background_index, "dimensionless")
    workers = _workers(workers=workers)
    if order not in (1, 2) or not isinstance(angular_order, int) or angular_order < 2:
        raise ValueError("Choose order 1 or 2 and at least two angular nodes.")
    if not (0 < wavelength < np.inf and 0 < background_index < np.inf):
        raise ValueError("Expected positive finite wavelength and background index.")
    propagation, electric, transverse, perpendicular = _incident_basis(direction=direction, polarization=polarization, ellipticity=ellipticity)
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
    if particles is not None:
        labels = np.asarray(particles)
        if labels.dtype.kind not in "iu" or labels.shape != active.shape or np.any(labels < 0) or not np.array_equal(labels != 0, active):
            raise ValueError("Provide positive particle labels exactly on the contrast cells")
        vertex_labels = np.zeros(len(points), dtype=labels.dtype)
        vertex_labels[cells[active]] = labels[active, None]
        if np.any(vertex_labels[cells[active]] != labels[active, None]):
            raise ValueError("Particle labels cannot share a vertex")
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
    dofs, count = _scattering_dofs(points=points, cells=cells, active=active, order=order, local_order=local_order)
    # Symmetric degree-four tetrahedron rule, normalized to unit volume.
    barycentric = np.full((11, 4), 0.25)
    barycentric[1:5] = (1 + 10 * np.eye(4)) / 14
    barycentric[5:] = 0.25 - np.sqrt(5 / 224)
    for row, edge in zip(barycentric[5:], edges):
        row[list(edge)] = 0.25 + np.sqrt(5 / 224)
    weights = np.repeat([-0.07893333333333334, 0.04573333333333333, 0.14933333333333335], [1, 4, 6])
    first, second = np.array(pairs).T

    def basis(*, indices, coordinates):
        """Evaluate oriented electric basis functions on a batch of cells."""
        grad = gradients[indices]
        left, right = grad[:, first], grad[:, second]
        whitney = coordinates[:, first, None] * right[:, None] - coordinates[:, second, None] * left[:, None]
        if order == 1:
            return whitney
        # Keep Whitney functions on every edge, adding the odd linear
        # edge moment and two independent tangential bubbles per face.
        factor = coordinates[:, factors, None]
        factor[:, 1:12:2] -= factor[:, :12:2]
        factor[:, :12:2] = 1
        return factor * whitney

    incident = np.exp(1j * wave * (centers @ propagation))[:, None] * electric
    solution = np.zeros(count + 1, complex)
    measures = mesh.measures
    rhs = np.zeros(count + 1, complex)
    local = None
    if active.any():
        phase = np.exp(1j * wave * ((vertices @ propagation) @ barycentric.T))
        local, force = assemble_elements(gradients=gradients, metric=metric, measures=measures, reaction=vacuum**2 * epsilon, source=(vacuum**2 * contrast[:, None]) * phase, polarization=electric, coordinates=barycentric, weights=weights, order=order, workers=workers)
        np.add.at(rhs, dofs, force)
        del force, phase
    solution[:-1], history, iterations, method = solve_edges(scattering=True, points=points, local=local, rhs=rhs[:-1], cells=cells, dofs=dofs, solver=solver, rtol=rtol, max_iterations=max_iterations, restart=restart, workers=workers)
    del local
    samples = None
    if reconstruct:
        # Evaluate the polynomial on each side of the material interface.
        sites = np.vstack((np.eye(4), np.eye(4)[edges].mean(1)))
        samples = np.empty((len(cells), 10, 3), complex)
        permutation = np.argsort(mesh.cells, axis=1).argsort(axis=1)
        lookup = np.zeros((4, 4), int)
        for k, (a, b) in enumerate(edges):
            lookup[a, b] = lookup[b, a] = 4 + k
        reorder = np.column_stack((permutation, lookup[permutation[:, np.array(edges)[:, 0]], permutation[:, np.array(edges)[:, 1]]]))
        for start in range(0, len(cells), 512):
            batch = slice(start, start + 512)
            values = basis(indices=batch, coordinates=sites)
            local_samples = np.einsum("cqia,ci->cqa", values, solution[dofs[batch]])
            samples[batch] = np.take_along_axis(local_samples, reorder[batch, :, None], axis=1)
    scattered = np.einsum("cia,ci->ca", basis(indices=slice(None), coordinates=barycentric[:1])[:, 0], solution[dofs])
    cosine, polar_weights = np.polynomial.legendre.leggauss(angular_order)
    azimuth = np.arange(2 * angular_order) * np.pi / angular_order
    radial = np.outer(np.cos(azimuth), transverse) + np.outer(np.sin(azimuth), perpendicular)
    directions = (cosine[:, None, None] * propagation + np.sqrt(1 - cosine**2)[:, None, None] * radial).reshape(-1, 3)
    solid_angles = np.repeat(polar_weights, len(azimuth)) * np.pi / angular_order
    # Fourier transform of equivalent polarization currents, including forward direction.
    observation = np.vstack((directions, propagation))
    amplitude = np.zeros_like(observation, dtype=complex)
    cell_absorption = np.zeros(len(measures))
    selected = np.flatnonzero(active)
    for start in range(0, len(selected), 128):
        indices = selected[start : start + 128]
        locations = barycentric @ vertices[indices]
        values = basis(indices=indices, coordinates=barycentric)
        total = np.einsum("cqia,ci->cqa", values, solution[dofs[indices]])
        total += np.exp(1j * wave * (locations @ propagation))[:, :, None] * electric
        volume = measures[indices, None] * weights
        cell_absorption[indices] = vacuum / background_index * np.sum(volume * epsilon[indices, None].imag * np.sum(abs(total) ** 2, axis=2), axis=1)
        source = (volume * contrast[indices, None])[:, :, None] * total
        amplitude += _radiation_sum(sites=locations.reshape(-1, 3), source=source.reshape(-1, 3), rays=observation, wave=wave)
    amplitude -= observation * (observation * amplitude).sum(1, keepdims=True)
    amplitude *= vacuum**2 / (4 * np.pi)
    extinction = 4 * np.pi / wave * np.vdot(electric, amplitude[-1]).imag
    angular_extinction = 4 * np.pi / wave * np.vdot(1j * np.cross(propagation, electric), amplitude[-1]).imag
    scattering = solid_angles @ np.sum(abs(amplitude[:-1]) ** 2, axis=1)
    # Split off the incident mean helicity and use energy balance for
    # that component. This reduces cancellation near circular polarization
    # while retaining the forward differential extinction for mixed states.
    helicity = np.sin(2 * np.deg2rad(ellipticity))
    angular_extinction += helicity * (cell_absorption.sum() + scattering - extinction)
    forces = None
    if particles is not None:
        forces = {}
        # Virtual translation of each particle. The P1 test function is one
        # on its vertices and zero elsewhere. Its gradient vanishes inside
        # the material, so only the surrounding host contributes.
        for label in np.unique(labels[active]):
            membership = vertex_labels[cells] == label
            shell = np.flatnonzero(membership.any(1) & ~membership.all(1))
            if not len(shell) or np.any(distance[cells[shell]] < depth * (1 - 1e-9)):
                raise ValueError("Leave a full host layer before the PML for particle forces")
            net = np.zeros(3)
            for start in range(0, len(shell), 512):
                group = shell[start : start + 512]
                grad = gradients[group]
                normal = -np.einsum("ni,nij->nj", membership[group], grad)
                left, right = grad[:, first], grad[:, second]
                curl = 2 * np.cross(left, right)
                coefficients = solution[dofs[group]]
                for coordinates, weight in zip(barycentric, weights):
                    whitney = coordinates[first, None] * right - coordinates[second, None] * left
                    curls = curl
                    if order == 2:
                        factors_at_point = coordinates[factors]
                        derivatives = grad[:, factors].copy()
                        factors_at_point[1:12:2] -= factors_at_point[:12:2]
                        factors_at_point[:12:2] = 1
                        derivatives[:, 1:12:2] -= derivatives[:, :12:2]
                        derivatives[:, :12:2] = 0
                        curls = curl * factors_at_point[None, :, None] + np.cross(derivatives, whitney)
                        whitney *= factors_at_point[None, :, None]
                    location = np.einsum("i,nij->nj", coordinates, vertices[group])
                    incoming = np.exp(1j * wave * (location @ propagation))[:, None] * electric
                    total_e = incoming + np.einsum("ni,nij->nj", coefficients, whitney)
                    total_h = np.cross(propagation, incoming) + np.einsum("ni,nij->nj", coefficients, curls) / (1j * wave)
                    # H is scaled by the host impedance. Subtract the uniform
                    # incident stress analytically to reduce cancellation.
                    traction = propagation * (normal @ propagation)[:, None]
                    for component in (total_e, total_h):
                        traction += (component * np.sum(component.conj() * normal, axis=1, keepdims=True)).real
                        traction -= 0.5 * normal * np.sum(abs(component) ** 2, axis=1, keepdims=True)
                    net += weight * (measures[group] @ traction)
            forces[int(label)] = net * background_index / 299792458.0
    return FreeSpaceResult(
        incident,
        scattered,
        directions,
        amplitude[:-1],
        solid_angles,
        float(scattering),
        float(cell_absorption.sum()),
        cell_absorption,
        float(extinction),
        count,
        history[-1],
        samples,
        method,
        iterations,
        tuple(history),
        tuple(propagation),
        background_index,
        wavelength,
        float(angular_extinction),
        forces,
    )
