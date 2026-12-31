"""Planar Maxwell resonances, dispersive media and modal networks."""

from dataclasses import dataclass
import numpy as np
from .forms import AffineElements
from .core.arrays import _magnitude, _numeric, _real
from .waveguide import Waveguide, WaveguideMesh, ConvergenceStudy, parameter_sweep
from .maxwell import MaxwellSolver, solve_backward_modes, solve_vector_modes, VectorModes, group_index, dispersion, sweep_vector_modes

__all__ = [
    "ConvergenceStudy",
    "GuidedPorts",
    "MaxwellSolver",
    "PlanarMaxwell",
    "Resonances",
    "VectorModes",
    "Waveguide",
    "WaveguideMesh",
    "connect_ports",
    "dispersion",
    "drude_lorentz",
    "group_index",
    "parameter_sweep",
    "solve_backward_modes",
    "solve_vector_modes",
    "sweep_vector_modes",
]


@dataclass(frozen=True)
class Resonances:
    """Complex frequencies in Hz, material Q, nodal modes (N, M) and reduced residuals."""

    frequency: np.ndarray
    quality: np.ndarray
    fields: np.ndarray
    residual: np.ndarray


@dataclass(frozen=True)
class GuidedPorts:
    """Power-wave S matrix, left channel count, propagation constants (rad/m) and nodal Ez fields by excitation."""

    scattering: np.ndarray
    left_count: int
    beta: np.ndarray
    fields: np.ndarray
    residuals: np.ndarray | None = None

    def excite(self, *, amplitudes):
        """Superpose coherent port inputs and return outgoing waves and nodal Ez.

        Parameters
        ----------
        amplitudes : complex array, shape (channels,)
            Incident amplitudes in scattering column order, in square root
            W/m for planar guides or square root W for volume guides.

        Returns
        -------
        tuple of ndarray
            Complex outgoing amplitudes and combined nodal Ez (V/m) for
            planar guides or free-edge integrals (V) for volume guides.
        """
        values = np.asarray(amplitudes, dtype=complex)
        if values.shape != self.beta.shape or not np.isfinite(values).all():
            raise ValueError("Provide one finite complex amplitude per channel.")
        return self.scattering @ values, self.fields @ values

    def reference_planes(self, *, left=0.0, right=0.0):
        """Return the S matrix at signed outward lead offsets in metres.

        Assume unchanged lossless leads and exp(-i omega t). Negative offsets
        remove propagation phase without changing channel power.
        """
        left = _magnitude(left, "m")
        right = _magnitude(right, "m")
        if not np.isfinite([left, right]).all() or np.ndim(left) or np.ndim(right):
            raise ValueError("Expected finite scalar offsets in metres.")
        offsets = np.where(np.arange(len(self.beta)) < self.left_count, left, right)
        phase = np.exp(1j * self.beta * offsets)
        return phase[:, None] * self.scattering * phase


class PlanarMaxwell:
    """Prepare small invariant-z Maxwell cells with exp(-i omega t).

    Parameters
    ----------
    mesh : FunctionSpace
        Linear triangular mesh in metres. Large Ez port problems use
        sparse LU and require the scipy extra. Dense resonances and
        Hz cells support at most 1600 vertices.
    permittivity : array_like
        Relative, nondispersive scalar or cellwise permittivity. For Hz
        also accepts symmetric in-plane tensors (2,2) or (T,2,2).
        Positive real part and nonnegative imaginary part are required.
    polarization : str
        'Ez' for longitudinal electric or 'Hz' for longitudinal magnetic
        field. Uses dense algebra for small unit cells.
    """

    dense_limit = 1600

    def __init__(self, *, mesh, permittivity=1, polarization="Ez"):
        permittivity = _magnitude(permittivity, "dimensionless")
        if mesh.points.shape[1] != 2 or mesh.order != 1 or polarization not in ("Ez", "Hz"):
            raise ValueError("Choose Ez or Hz on a P1 triangular mesh")
        self._sparse_ports = len(mesh.points) > self.dense_limit
        if self._sparse_ports and polarization != "Ez":
            raise ValueError("Large planar meshes support only Ez port solves")
        self.mesh = mesh
        self._epsilon = None
        self.polarization = polarization
        eps = _numeric(values=permittivity, name="permittivity")
        if eps.shape in ((), (len(mesh.cells),)):
            if np.any(eps.real <= 0) or np.any(eps.imag < 0):
                raise ValueError("Expected a passive dielectric")
            if polarization == "Ez":
                self._epsilon = np.broadcast_to(eps, (len(mesh.cells),)).copy()
                if self._sparse_ports:
                    self.stiffness = mesh.stiffness().to_scipy()
                    self.mass = mesh.mass(coefficient=eps).to_scipy()
                else:
                    self.stiffness = mesh.stiffness().toarray()
                    self.mass = mesh.mass(coefficient=eps).toarray()
            else:
                self.stiffness = mesh.stiffness(coefficient=1 / eps).toarray()
                self.mass = mesh.mass().toarray()
        else:
            if polarization != "Hz" or eps.shape not in ((2, 2), (len(mesh.cells), 2, 2)) or not np.array_equal(eps, eps.swapaxes(-1, -2)) or np.min(np.linalg.eigvalsh(eps.real)) <= 0 or np.min(np.linalg.eigvalsh(eps.imag)) < 0:
                raise ValueError("Expected a symmetric passive in-plane Hz tensor")
            rotation = np.array([[0, 1], [-1, 0]])
            self.stiffness = AffineElements(space=mesh).tensor_stiffness(tensor=rotation.T @ np.linalg.inv(eps) @ rotation).toarray()
            self.mass = mesh.mass().toarray()
        self.lossy = bool(np.any(eps.imag))

    def solve(self, *, count=4, wavevector=None):
        """Find lowest frequencies with PEC walls or rectangular Bloch seams.

        Parameters
        ----------
        count : int
            Number of modes. Periodic Gamma includes the zero mode.
        wavevector : array_like, optional
            (kx, ky) in radians per metre. Opposite boundaries require
            matching nodes with u(x+L)=exp(i k L) u(x).

        Returns
        -------
        Resonances
            Peak-normalized modes in ascending real frequency. Infinite
            Q denotes no material decay. PEC Hz excludes the static mode.
        """
        if self._sparse_ports:
            raise ValueError("Large planar meshes support only Ez port solves")
        wavevector = _magnitude(wavevector, "1/m")
        points = self.mesh.points
        indices = np.arange(len(points))
        phase = np.ones(len(points))
        if wavevector is None:
            if self.polarization == "Ez":
                indices = np.setdiff1d(indices, self.mesh.boundary_facets)
            phase = phase[indices]
            mapping = np.arange(len(indices))
        else:
            k = _real(values=wavevector, name="wavevector")
            if k.shape != (2,):
                raise ValueError("Supply two wavevector components")
            phase = phase.astype(complex)
            lengths = np.ptp(points, axis=0)
            representatives = indices.copy()
            for axis in (0, 1):
                lower = points[:, axis].min()
                left = np.flatnonzero(abs(points[:, axis] - lower) < lengths[axis] * 1e-10)
                right = np.flatnonzero(abs(points[:, axis] - points[:, axis].max()) < lengths[axis] * 1e-10)
                left = left[np.argsort(points[left, 1 - axis])]
                right = right[np.argsort(points[right, 1 - axis])]
                if len(left) != len(right) or np.any(abs(points[left, 1 - axis] - points[right, 1 - axis]) > 1e-10 * lengths[1 - axis]):
                    raise ValueError("Bloch seams require matching opposite nodes")
                representatives[right] = representatives[left]
                phase[right] *= np.exp(1j * k[axis] * lengths[axis])
            _, mapping = np.unique(representatives, return_inverse=True)
        skip = int(wavevector is None and self.polarization == "Hz")
        if type(count) is not int or count < 1 or count + skip > len(np.unique(mapping)):
            raise ValueError("Choose fewer modes or refine the mesh")

        def reduce_form(matrix):
            """Assemble P* A P, accumulating both seam and corner contributions."""
            if wavevector is None:
                return matrix[np.ix_(indices, indices)]
            n = mapping.max() + 1
            result = np.zeros((n, n), complex)
            rows, cols = np.nonzero(matrix)
            np.add.at(result, (mapping[rows], mapping[cols]), phase[rows].conj() * matrix[rows, cols] * phase[cols])
            return result

        stiffness = reduce_form(self.stiffness)
        mass = reduce_form(self.mass)
        if self.lossy:
            values, vectors = np.linalg.eig(np.linalg.solve(mass, stiffness))
        else:
            inverse = np.linalg.inv(np.linalg.cholesky(mass))
            values, basis = np.linalg.eigh(inverse @ stiffness @ inverse.conj().T)
            vectors = inverse.conj().T @ basis
        # Only the constant mode on a periodic or Neumann cell is static.
        if skip or (wavevector is not None and np.max(abs(phase - 1)) < 1e-13):
            values[np.argmin(abs(values))] = 0
        frequency = np.sqrt(values.astype(complex)) * 299792458 / (2 * np.pi)
        chosen = np.argsort(frequency.real)[skip : skip + count]
        frequency = frequency[chosen]
        values = values[chosen]
        modes = vectors[:, chosen]
        modes = modes / np.max(abs(modes), axis=0)
        defect = stiffness @ modes - (mass @ modes) * values
        residual = np.linalg.norm(defect, axis=0) / (np.linalg.norm(stiffness) * np.linalg.norm(modes, axis=0) + np.finfo(float).tiny)
        fields = np.zeros((len(points), count), complex)
        fields[indices] = phase[:, None] * modes[mapping]
        quality = np.divide(frequency.real, -2 * frequency.imag, out=np.full(count, np.inf), where=frequency.imag < 0)
        return Resonances(frequency, quality, fields, residual)

    def ports(self, *, wavelength):
        """Excite every propagating Ez channel of a two-ended planar device.

        Parameters
        ----------
        wavelength : float
            Positive vacuum wavelength in metres. The x-normal ports
            must span the transverse interval and touch lossless leads.
            The remaining exterior is a perfect electric conductor.
            Lead permittivity follows the cells incident on the end edges.

        Returns
        -------
        GuidedPorts
            Incoming columns and outgoing rows ordered left then right,
            decreasing propagation constant at each port. Each incident
            mode carries one W/m of time-averaged power per unit z.
            Evanescent channels enter the radiation operator only.
        """
        wavelength = _magnitude(wavelength, "m")
        if self._epsilon is None or not 0 < wavelength < np.inf:
            raise ValueError("Choose Ez and a positive vacuum wavelength")
        mesh = self.mesh
        x, y = mesh.points.T
        k = 2 * np.pi / wavelength
        operator = (self.stiffness - k**2 * self.mass).astype(complex)
        free = np.ones(len(x), bool)
        free[np.unique(mesh.boundary_facets)] = False
        edges = {}
        for i, j in ((0, 1), (1, 2), (2, 0)):
            for cell, (a, b) in enumerate(mesh.cells[:, [i, j]]):
                edges[min(a, b), max(a, b)] = cell
        ports = []
        for plane in (x.min(), x.max()):
            nodes = np.flatnonzero(abs(x - plane) < np.ptp(x) * 1e-10)
            nodes = nodes[np.argsort(y[nodes])]
            if len(nodes) < 3 or y[nodes[0]] != y.min() or y[nodes[-1]] != y.max():
                raise ValueError("Resolve the full guide height at each x port")
            mass = np.zeros((len(nodes), len(nodes)))
            pencil = np.zeros_like(mass)
            for i, (a, b) in enumerate(zip(nodes[:-1], nodes[1:])):
                cell = edges.get((min(a, b), max(a, b)))
                if cell is None or self._epsilon[cell].imag != 0:
                    raise ValueError("Port edges must form a continuous lossless lead")
                length = y[b] - y[a]
                local = length * np.array([[2, 1], [1, 2]]) / 6
                mass[i : i + 2, i : i + 2] += local
                pencil[i : i + 2, i : i + 2] += k**2 * self._epsilon[cell].real * local - np.array([[1, -1], [-1, 1]]) / length
            nodes = nodes[1:-1]
            free[nodes] = True
            mass = mass[1:-1, 1:-1]
            inverse = np.linalg.inv(np.linalg.cholesky(mass))
            values, basis = np.linalg.eigh(inverse @ pencil[1:-1, 1:-1] @ inverse.T)
            # Choose the outgoing square root. Imaginary beta decays into the lead.
            if np.min(abs(values)) < k**2 * 1e-11:
                raise ValueError("Move the frequency away from mode cutoff")
            beta = np.sqrt(values[::-1].astype(complex))
            propagating = int(np.count_nonzero(values > 0))
            if not propagating:
                raise ValueError("No propagating mode at one of the ports")
            modes = inverse.T @ basis[:, ::-1]
            modes *= np.sign(modes[np.argmax(abs(modes), axis=0), np.arange(len(nodes))])
            traces = mass @ modes
            radiation = 1j * (traces * beta) @ traces.T
            if self._sparse_ports:
                from scipy.sparse import coo_matrix

                # Only the two lead traces are dense. Scatter their blocks
                # directly without allocating a dense domain matrix.
                indices = (np.repeat(nodes, len(nodes)), np.tile(nodes, len(nodes)))
                operator = operator - coo_matrix((radiation.ravel(), indices), shape=operator.shape)
            else:
                operator[np.ix_(nodes, nodes)] -= radiation
            ports.append((nodes, traces[:, :propagating], beta[:propagating].real))
        beta = np.concatenate([port[2] for port in ports])
        traces = np.zeros((len(x), len(beta)))
        left = len(ports[0][2])
        traces[ports[0][0], :left] = ports[0][1]
        traces[ports[1][0], left:] = ports[1][1]
        normalization = np.sqrt(2 * 376.730313668 * k / beta)
        fields = np.zeros_like(traces, dtype=complex)
        rhs = -2j * traces[free] * (beta * normalization)
        if self._sparse_ports:
            from scipy.sparse.linalg import splu

            factor = splu(operator[free][:, free].tocsc())
            fields[free] = factor.solve(rhs)
        else:
            fields[free] = np.linalg.solve(operator[np.ix_(free, free)], rhs)
        scattering = (traces.T @ fields) / normalization[:, None] - np.eye(len(beta))
        return GuidedPorts(scattering, left, beta, fields)

    def bands(self, *, wavevectors, count=4):
        """Return sorted frequencies in Hz (samples, count) for (samples, 2) rad/m."""
        wavevectors = _magnitude(wavevectors, "1/m")
        path = _real(values=wavevectors, name="wavevectors")
        if path.ndim != 2 or path.shape[1] != 2 or not len(path):
            raise ValueError("Provide a nonempty wavevector path")
        return np.stack([self.solve(wavevector=k, count=count).frequency for k in path])


def drude_lorentz(*, wavelength, background=1, plasma=0, damping=0, oscillators=()) -> np.ndarray:
    """Evaluate passive relative permittivity for exp(-i omega t).

    Parameters
    ----------
    wavelength : array_like
        Positive vacuum wavelengths in metres.
    background : float
        High-frequency relative permittivity.
    plasma, damping : float
        Free-carrier plasma and damping angular frequencies in rad/s.
    oscillators : sequence
        Triples (dimensionless strength, resonance rad/s, linewidth rad/s).

    Returns
    -------
    ndarray
        Complex relative permittivity at each wavelength.
    """
    wavelength = _magnitude(wavelength, "m")
    wavelength = _real(values=wavelength, name="wavelength")
    if np.any(wavelength <= 0) or not (0 < background < np.inf and 0 <= plasma < np.inf and 0 <= damping < np.inf):
        raise ValueError("Invalid Drude parameters")
    omega = 2 * np.pi * 299792458 / wavelength
    epsilon = background - plasma**2 / (omega * (omega + 1j * damping))
    for strength, resonance, width in oscillators:
        if not (0 <= strength < np.inf and 0 < resonance < np.inf and 0 < width < np.inf):
            raise ValueError("Invalid Lorentz oscillator")
        epsilon = epsilon + strength * resonance**2 / (resonance**2 - omega**2 - 1j * width * omega)
    return epsilon


def connect_ports(*, scattering, links, propagation=None) -> np.ndarray:
    """Eliminate internal guided channels with all multiple reflections.

    Parameters
    ----------
    scattering : sequence of array_like
        Power-normalized square matrices (..., ports, ports). Leading
        wavelength and design axes broadcast. Match mode order at links.
    links : sequence
        Pairs of distinct channel indices in concatenated order. Connect
        like modes, each at most once.
    propagation : array_like, optional
        Reciprocal complex field transmission (..., links) for each path,
        e.g. exp(1j*beta*length). Defaults to coincident planes.

    Returns
    -------
    ndarray
        Complex S matrices in original order of external channels.
        A singular closed feedback loop raises ValueError.
    """
    blocks = [_numeric(values=s, name="scattering") for s in scattering]
    if not blocks or any(s.ndim < 2 or not s.shape[-1] or s.shape[-1] != s.shape[-2] for s in blocks):
        raise ValueError("Expected square modal matrices")
    n = sum(s.shape[-1] for s in blocks)
    pairs = np.asarray(links)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs) or pairs.dtype.kind not in "iu" or pairs.min() < 0 or pairs.max() >= n or len(np.unique(pairs)) != pairs.size or pairs.size == n:
        raise ValueError("Connect distinct channel pairs and leave external ports")
    gain = np.ones(len(pairs)) if propagation is None else _numeric(values=propagation, name="propagation")
    if not gain.ndim or gain.shape[-1] != len(pairs) or np.any(abs(gain) > 1 + 1e-12):
        raise ValueError("Provide one passive transmission amplitude per link.")
    batch = np.broadcast_shapes(gain.shape[:-1], *(s.shape[:-2] for s in blocks))
    network = np.zeros((*batch, n, n), complex)
    offset = 0
    for block in blocks:
        end = offset + block.shape[-1]
        network[..., offset:end, offset:end] = block
        offset = end
    internal = pairs.ravel()
    opposite = pairs[:, ::-1].ravel()
    external = np.setdiff1d(np.arange(n), internal)
    factors = np.repeat(gain, 2, axis=-1)[..., None]
    loop = factors * network[..., opposite[:, None], internal]
    drive = factors * network[..., opposite[:, None], external]
    try:
        incoming = np.linalg.solve(np.eye(len(internal)) - loop, drive)
    except np.linalg.LinAlgError as error:
        raise ValueError("Singular internal feedback. Check disconnected resonators and path loss.") from error
    return network[..., external[:, None], external] + network[..., external[:, None], internal] @ incoming
