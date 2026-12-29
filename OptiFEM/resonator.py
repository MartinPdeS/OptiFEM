"""Vector edge-element resonances and driven fields on linear tetrahedra."""

from dataclasses import dataclass
import numpy as np
from .photonics import GuidedPorts
from .space import SparseMatrix
from .core.arrays import _magnitude, _numeric, _real

_C = 299792458.0
_MU = 1.25663706212e-6


@dataclass(frozen=True)
class VectorResonances:
    """Frequencies (Hz), decay Q, relative residuals and edge integrals (edges, modes)."""

    frequency: np.ndarray
    quality: np.ndarray
    residual: np.ndarray
    integrals: np.ndarray


class MaxwellVolume:
    """First-order Whitney discretization with exp(-i omega t).

    Parameters
    ----------
    mesh : FunctionSpace
        Linear tetrahedra in metres.
    permittivity : array_like
        Passive isotropic relative permittivity, scalar or (T,), or
        symmetric positive dielectric tensors (3,3) or (T,3,3).
    wavevector : array_like, optional
        Cartesian Bloch vector (rad/m). Opposite faces must have the
        same triangulation. Defaults to perfectly conducting walls.
    jacobian : array_like, optional
        Constant or cellwise complex coordinate-stretch Jacobian for
        transformed layers. The outer wall is still conducting.
        Use a frequency-independent stretch for the eigenproblem.
    radiation : bool, optional
        Retain exterior edges for open_ports. Other solves will see free walls.
    port_axis : int, optional
        Open both end planes normal to this axis for guided ports.
        The cross sections must be simply connected and filled with
        lossless positive isotropic media. Other walls are PEC.
    port_faces : sequence of integer arrays, optional
        Alternative to port_axis. Each array indexes mesh.boundary_facets
        for one planar aperture with a PEC rim. Supply two or more disjoint,
        simply connected patches in launch order. Their normals may differ.
        Provide a uniform lead along each outward normal. After ports(),
        port_counts gives the channel count of each aperture in that order.
    """

    def __init__(self, *, mesh, permittivity=1.0, wavevector=None, jacobian=None, port_axis=None, port_faces=None, radiation=False):
        permittivity = _magnitude(permittivity, "dimensionless")
        wavevector = _magnitude(wavevector, "1/m")
        jacobian = _magnitude(jacobian, "dimensionless")
        if mesh.cells.shape[1] != 4 or mesh.points.shape[1] != 3 or mesh.order != 1:
            raise ValueError("Use linear tetrahedra")
        self.mesh = mesh
        self.lossless = jacobian is None and wavevector is None and not np.iscomplexobj(permittivity) and np.all(np.asarray(permittivity) > 0) if np.ndim(permittivity) <= 1 else False
        self.cells = cells = np.sort(mesh.cells, axis=1)
        n = len(cells)
        a, b = np.triu_indices(4, 1)
        # Sorted vertex pairs have the same ordering as their packed keys.
        stride = len(mesh.points)
        keys, index = np.unique(cells[:, a].astype(np.int64) * stride + cells[:, b], return_inverse=True)
        self.edges = np.column_stack(np.divmod(keys, stride))
        self.local = index.reshape(n, 6)
        self.port_axis = port_axis
        if port_axis is not None and (port_axis not in (0, 1, 2) or wavevector is not None or jacobian is not None):
            raise ValueError("Choose one Cartesian port axis without periodic seams or layers")
        self.radiation = radiation
        if radiation and any(x is not None for x in (wavevector, jacobian, port_axis, port_faces)):
            raise ValueError("Use open_ports alone on an unconstrained radiation volume")
        self.ends = []
        if port_faces is not None and (port_axis is not None or wavevector is not None or jacobian is not None):
            raise ValueError("Choose either port faces or an axis without seams or layers")
        if wavevector is None:
            rims = set()
            i, j = np.triu_indices(3, 1)
            facets = np.sort(mesh.boundary_facets, axis=1)
            if port_axis is not None:
                z = mesh.points[:, port_axis]
                closed = np.ones(len(facets), bool)
                for plane in (z.min(), z.max()):
                    mask = np.all(abs(z[facets] - plane) < np.ptp(z) * 1e-10, axis=1)
                    if not mask.any():
                        raise ValueError("Both ends must be planar")
                    self.ends.append(facets[mask])
                    closed[mask] = False
                facets = facets[closed]
            elif port_faces is not None:
                closed = np.ones(len(facets), bool)
                self.frames = []
                for group in port_faces:
                    ids = np.asarray(group)
                    if ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= len(facets) or len(np.unique(ids)) != len(ids) or not closed[ids].all():
                        raise ValueError("Use disjoint nonempty port face indices")
                    closed[ids] = False
                    faces = facets[ids]
                    xyz = mesh.points[np.unique(faces)]
                    _, lengths, axes = np.linalg.svd(xyz - xyz.mean(0), full_matrices=False)
                    if lengths[2] > lengths[0] * 1e-10:
                        raise ValueError("Each port must be planar")
                    edges, counts = np.unique(faces[:, np.stack((i, j), axis=1)].reshape(-1, 2), axis=0, return_counts=True)
                    rim = edges[counts == 1]
                    # A simply connected triangulated disk has Euler number one.
                    if len(xyz) - len(edges) + len(faces) != 1 or np.any(counts > 2) or not len(rim) or np.any(np.unique(rim, return_counts=True)[1] != 2):
                        raise ValueError("Use one simply connected port aperture per group")
                    adjacency = {}
                    for a0, b0 in edges:
                        adjacency.setdefault(a0, []).append(b0)
                        adjacency.setdefault(b0, []).append(a0)
                    seen = set()
                    queue = [faces[0, 0]]
                    while queue:
                        node = queue.pop()
                        if node not in seen:
                            seen.add(node)
                            queue.extend(adjacency[node])
                    if len(seen) != len(xyz):
                        raise ValueError("A port must be connected")
                    rims.update(map(tuple, rim))
                    self.ends.append(faces)
                    self.frames.append(axes[:2].T)
                if len(self.ends) < 2:
                    raise ValueError("Provide at least two ports")
                facets = facets[closed]
            surface = facets[:, np.stack((i, j), axis=1)].reshape(-1, 2)
            active = np.ones(len(keys), bool)
            if not radiation:
                if rims:
                    surface = np.vstack((surface, list(rims)))
                active[np.searchsorted(keys, surface[:, 0].astype(np.int64) * stride + surface[:, 1])] = False
            self.phase = active.astype(float)
            self.map = np.where(active, active.cumsum() - 1, 0)
        else:
            if jacobian is not None:
                raise ValueError("Separate periodic and stretched domains")
            k = _real(values=wavevector, name="wavevector")
            if k.shape != (3,):
                raise ValueError("Supply three Bloch components")
            L = np.ptp(mesh.points, axis=0)
            point = (mesh.points - mesh.points.min(axis=0)) / L
            # Identify translated edges by their midpoint and signed tangent.
            # Endpoint equivalence alone merges distinct edges on short periods.
            starts, ends = point[self.edges].transpose(1, 0, 2)
            mid = (starts + ends) / 2
            tangent = np.round(ends - starts, 11)
            axis = np.argmax(abs(tangent) > 0, axis=1)
            sign = np.sign(tangent[np.arange(len(tangent)), axis])
            upper = np.isclose(mid, 1, rtol=0, atol=1e-11)
            lower = np.isclose(mid, 0, rtol=0, atol=1e-11)
            keys = np.round(np.hstack((mid - upper, tangent * sign[:, None])), 10)
            _, mapping, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
            self.map = mapping.ravel()
            if np.any(sign == 0) or not np.array_equal(counts[self.map], 2 ** (upper | lower).sum(1)):
                raise ValueError("Opposite faces require matching periodic edges")
            self.phase = sign * np.exp(1j * ((upper * L) @ k))
        if not np.any(self.phase):
            raise ValueError("No unconstrained edges")
        self.size = int(self.map.max()) + 1
        self.dofs = self.map[self.local]
        self.orientation = self.phase[self.local]
        eps = _numeric(values=permittivity, name="permittivity")
        if self.ends or radiation:
            if eps.shape not in ((), (n,)):
                raise ValueError("Use scalar port materials")
            self.port_eps = np.broadcast_to(eps, (n,)).copy()
        if eps.shape in ((), (n,)):
            if np.any(eps.imag < 0) or np.any(abs(eps) == 0):
                raise ValueError("Use nonzero passive permittivity")
            eps = np.broadcast_to(eps, (n,))[:, None, None]
        elif eps.shape in ((3, 3), (n, 3, 3)):
            if not np.allclose(eps, eps.swapaxes(-1, -2)) or np.min(np.linalg.eigvalsh(eps.real)) <= 0 or np.min(np.linalg.eigvalsh(eps.imag)) < 0:
                raise ValueError("Expected a passive symmetric dielectric tensor")
            eps = np.broadcast_to(eps, (n, 3, 3))
        else:
            raise ValueError("Expected scalar or 3 by 3 cell permittivity")
        stretch = None if jacobian is None else np.broadcast_to(_numeric(values=jacobian, name="jacobian"), (n, 3, 3))
        dtype = np.result_type(self.orientation, float if stretch is None else stretch)
        self.stiffness = np.empty((n, 6, 6), dtype=dtype)
        self.mass = np.empty((n, 6, 6), dtype=np.result_type(dtype, eps))
        self.curl = np.empty((n, 6, 3))
        self.basis = np.empty_like(self.curl)
        # Exact barycentric moments of Whitney products. Each column maps
        # the 16 gradient inner products to one entry of the local mass.
        moments = (1 + np.eye(4)) / 20
        transform = np.zeros((16, 6, 6))
        for u, v, sign in ((a, b, 1), (b, a, -1)):
            for x, y, other in ((a, b, 1), (b, a, -1)):
                transform[4 * v[:, None] + y, np.arange(6)[:, None], np.arange(6)] += sign * other * moments[u[:, None], x]
        volumes = mesh.measures
        for start in range(0, n, 2048):
            block = slice(start, start + 2048)
            vertices = mesh.points[cells[block]]
            inverse = np.linalg.inv(vertices[:, 1:] - vertices[:, :1])
            grad = np.concatenate((-inverse.sum(axis=2, keepdims=True), inverse), axis=2).transpose(0, 2, 1)
            curl = 2 * np.cross(grad[:, a], grad[:, b])
            self.curl[block] = curl
            self.basis[block] = (grad[:, b] - grad[:, a]) / 4
            phase = self.orientation[block]
            weights = volumes[block, None, None] * phase.conj()[:, :, None] * phase[:, None, :]
            material = eps[block]
            dual = curl
            if stretch is not None:
                J = stretch[block]
                determinant = np.linalg.det(J)[:, None, None]
                if np.any(abs(determinant) < 1e-14):
                    raise ValueError("Singular stretch")
                inv = np.linalg.inv(J)
                dual = curl @ ((J.transpose(0, 2, 1) @ J) / determinant)
                material = determinant * ((inv * material if material.shape[-1] == 1 else inv @ material) @ inv.transpose(0, 2, 1))
            self.stiffness[block] = weights * (dual @ curl.transpose(0, 2, 1))
            gram = (grad * material if material.shape[-1] == 1 else grad @ material) @ grad.transpose(0, 2, 1)
            self.mass[block] = weights * (gram.reshape(-1, 16) @ transform.reshape(16, 36)).reshape(-1, 6, 6)

    def _assemble(self, local):
        """Scatter an already oriented edge matrix."""
        rows = np.broadcast_to(self.dofs[:, :, None], local.shape)
        columns = np.broadcast_to(self.dofs[:, None, :], local.shape)
        return SparseMatrix.from_coo(size=self.size, rows=rows.ravel(), columns=columns.ravel(), values=local.ravel())

    def apply(self, *, values, wavelength):
        """Apply the driven Maxwell pencil without assembling a global matrix."""
        wavelength = _magnitude(wavelength, "m")
        data = _numeric(values=values, name="edge values")
        if data.shape != (self.size,) or not 0 < wavelength < np.inf:
            raise ValueError("Supply one value per free edge and positive wavelength")
        local = data[self.dofs]
        product = np.einsum("tij,tj->ti", self.stiffness, local) - (2 * np.pi / wavelength) ** 2 * np.einsum("tij,tj->ti", self.mass, local)
        ids = self.dofs.ravel()
        result = np.bincount(ids, weights=product.real.ravel(), minlength=self.size)
        if np.iscomplexobj(product):
            result = result + 1j * np.bincount(ids, weights=product.imag.ravel(), minlength=self.size)
        return result

    def modes(self, *, target, count=3, tolerance=1e-9):
        """Find nonstatic modes close to a complex target in Hz.

        Parameters
        ----------
        target : complex
            Nonzero shift near the requested resonances in Hz.
        count : int
            Number of physical modes.
        tolerance : float
            Relative eigensolver tolerance.

        Returns
        -------
        VectorResonances
            Shift-invert Ritz pairs. Requires optional SciPy above 240
            free edges. A stretched domain includes layer modes. Check
            stability under changes of layer thickness and stretch.
        """
        target = _magnitude(target, "Hz")
        if self.ends:
            raise ValueError("Use ports for open guides")
        if not np.isfinite(target) or np.real(target) <= 0 or not 0 < tolerance < 1 or type(count) is not int or count < 1 or count >= self.size - 1:
            raise ValueError("Check frequency, tolerance and requested mode count")
        scale = (2 * np.pi * target / _C) ** 2
        mass = self._assemble(self.mass)
        stiffness = self._assemble(self.stiffness)
        if self.size <= 240:
            values, vectors = np.linalg.eig(np.linalg.solve(mass.toarray(), stiffness.toarray()))
        else:
            from scipy.sparse.linalg import LinearOperator, eigs

            factor = self._assemble(self.stiffness - scale * self.mass).factorize()
            operator = LinearOperator((self.size, self.size), matvec=lambda v: factor.solve(rhs=mass @ v), dtype=np.result_type(self.mass, scale))
            inverse, vectors = eigs(operator, k=min(self.size - 2, count + 5), which="LM", tol=tolerance, v0=np.random.default_rng(42).standard_normal(self.size))
            values = scale + 1 / inverse
        valid = np.flatnonzero(abs(values) > abs(scale) * 1e-8)
        if len(valid) < count:
            raise RuntimeError("Move the shift closer to the physical spectrum")
        frequency = np.sqrt(values.astype(complex)) * _C / (2 * np.pi)
        chosen = valid[np.argsort(abs(frequency[valid] - target))[:count]]
        frequency = frequency[chosen]
        fields = vectors[:, chosen]
        lhs = stiffness @ fields
        rhs = (mass @ fields) * values[chosen]
        residual = np.linalg.norm(lhs - rhs, axis=0) / (np.linalg.norm(lhs, axis=0) + np.linalg.norm(rhs, axis=0))
        if not np.isfinite(residual).all() or residual.max() > max(1e-6, 100 * tolerance):
            raise RuntimeError("Unresolved Maxwell eigenpair. Adjust the shift or refine the mesh.")
        quality = np.divide(frequency.real, -2 * frequency.imag, out=np.full(count, np.inf), where=frequency.imag < -1e-12 * frequency.real)
        return VectorResonances(frequency, quality, residual, fields)

    def electric(self, *, values):
        """Recover centroid electric vectors (T, 3) from one free-edge vector."""
        field = _numeric(values=values, name="edge values")
        if field.shape != (self.size,):
            raise ValueError("Expected a single free-edge solution")
        return np.einsum("ti,tij->tj", field[self.dofs] * self.orientation, self.basis)

    def magnetic(self, *, values, wavelength):
        """Recover centroid H for an unstretched nonmagnetic device.

        Parameters
        ----------
        values : array_like, shape (free edges,)
            Complex electric line integrals in volts.
        wavelength : float
            Vacuum wavelength in metres.

        Returns
        -------
        ndarray, shape (tetrahedra, 3)
            Magnetic field in A/m for exp(-i omega t). Use in physical
            cells outside transformed absorbing layers.
        """
        wavelength = _magnitude(wavelength, "m")
        field = _numeric(values=values, name="edge values")
        if field.shape != (self.size,) or not 0 < wavelength < np.inf:
            raise ValueError("Expected one free-edge vector and a positive wavelength.")
        rotation = np.einsum("ti,tij->tj", field[self.dofs] * self.orientation, self.curl)
        return rotation / (1j * 2 * np.pi * _C * _MU / wavelength)

    def drive(self, *, wavelength, current):
        """Solve for edge integrals due to cellwise current density (T,3) in A/m².

        Use a distributed current sheet for a beam or normalize a localized
        current by its support volume for an electric dipole. PEC boundaries
        reflect unless an absorbing layer is supplied.
        """
        wavelength = _magnitude(wavelength, "m")
        current = _magnitude(current, "A/m**2")
        if self.ends:
            raise ValueError("Use guided port excitations")
        density = _numeric(values=current, name="current")
        if density.shape != (len(self.cells), 3) or not 0 < wavelength < np.inf:
            raise ValueError("Check current shape and wavelength")
        k = 2 * np.pi / wavelength
        forcing = np.einsum("tij,tj->ti", self.basis, density) * self.orientation.conj()
        rhs = np.zeros(self.size, complex)
        np.add.at(rhs, self.dofs, forcing * self.mesh.measures[:, None] * (1j * k * _C * _MU))
        return self._assemble(self.stiffness - k * k * self.mass).solve(rhs=rhs)

    def transient(self, *, initial, step, steps, velocity=None):
        """Yield unforced lossless PEC fields by average-acceleration Newmark.

        Parameters
        ----------
        initial, velocity : array_like
            Free-edge electric integrals and time derivatives in V and V/s.
            Use divergence-free initial data to exclude static gradients.
        step : float
            Time step in seconds. Resolve the shortest excited period.
        steps : int
            Number of time steps after the initial state.

        Yields
        ------
        tuple
            Time, field and field derivative. Uses one factorization.
        """
        step = _magnitude(step, "s")
        if not self.lossless or self.ends or not 0 < step < np.inf or type(steps) is not int or steps < 1:
            raise ValueError("Choose a lossless positive scalar PEC model and valid time steps")
        field = _numeric(values=initial, name="initial").copy()
        rate = np.zeros_like(field) if velocity is None else _numeric(values=velocity, name="velocity").copy()
        if field.shape != (self.size,) or rate.shape != field.shape:
            raise ValueError("Supply free-edge vectors")
        mass = self._assemble(self.mass)
        stiffness = self._assemble(self.stiffness)
        factor = self._assemble(self.mass + (0.5 * step * _C) ** 2 * self.stiffness).factorize()
        yield 0.0, field.copy(), rate.copy()
        for i in range(1, steps + 1):
            mean = factor.solve(rhs=mass @ rate - (step * 0.5 * _C**2) * (stiffness @ field))
            field = field + step * mean
            rate = 2 * mean - rate
            yield step * i, field.copy(), rate.copy()

    def dipole(self, *, wavelength, position, moment):
        """Solve an electric point source of complex moment (C m) at position (m).

        The singular source is evaluated in the containing tetrahedron.
        Avoid cell interfaces and compare fields away from the source.
        """
        wavelength = _magnitude(wavelength, "m")
        position = _magnitude(position, "m")
        moment = _magnitude(moment, "C*m")
        xyz = _real(values=position, name="position")
        p = _numeric(values=moment, name="moment")
        if self.ends or xyz.shape != (3,) or p.shape != (3,) or not 0 < wavelength < np.inf:
            raise ValueError("Use a closed or stretched domain and three dipole components")
        vertices = self.mesh.points[self.cells]
        inv = np.linalg.inv(vertices[:, 1:] - vertices[:, :1])
        local = np.einsum("ti,tij->tj", xyz - vertices[:, 0], inv)
        bary = np.column_stack((1 - local.sum(1), local))
        candidates = np.flatnonzero(bary.min(1) > 1e-10)
        if len(candidates) != 1:
            raise ValueError("Place the dipole strictly inside one tetrahedron")
        cell = candidates[0]
        gradients = np.vstack((-inv[cell].sum(1), inv[cell].T))
        a, b = np.triu_indices(4, 1)
        basis = bary[cell, a, None] * gradients[b] - bary[cell, b, None] * gradients[a]
        k = 2 * np.pi / wavelength
        rhs = np.zeros(self.size, complex)
        np.add.at(rhs, self.dofs[cell], _MU * (_C * k) ** 2 * (basis @ p) * self.orientation[cell].conj())
        return self._assemble(self.stiffness - k * k * self.mass).solve(rhs=rhs)

    def second_harmonic(self, *, pump, wavelength, susceptibility):
        """Return undepleted second-harmonic edge integrals at half the pump wavelength.

        Parameters
        ----------
        pump : array_like
            Complex pump electric field at cell centres (T,3) in V/m.
        wavelength : float
            Pump vacuum wavelength in metres. Construct this solver with
            the permittivity at the second harmonic.
        susceptibility : array_like
            Second-order tensor (3,3,3) or per cell in m/V. Inputs
            use peak amplitudes, so the 2ω polarization has a factor 1/2.
        """
        wavelength = _magnitude(wavelength, "m")
        susceptibility = _magnitude(susceptibility, "m/V")
        field = _numeric(values=pump, name="pump")
        chi = _numeric(values=susceptibility, name="susceptibility")
        if field.shape != (len(self.cells), 3) or chi.shape not in ((3, 3, 3), (len(self.cells), 3, 3, 3)) or not 0 < wavelength < np.inf:
            raise ValueError("Check pump and nonlinear susceptibility")
        polarization = 0.5 / (_MU * _C**2) * np.einsum("...ijk,...j,...k->...i", chi, field, field)
        return self.drive(wavelength=wavelength / 2, current=(-4j * np.pi * _C / wavelength) * polarization)

    def port_derivative(self, *, wavelength, incident, outgoing, cells):
        """Differentiate a complex transmission or reflection amplitude.

        Parameters
        ----------
        wavelength : float
            Vacuum wavelength in metres.
        incident, outgoing : int
            Global power-normalized channel indices, lower port first.
        cells : integer array_like
            Interior tetrahedra with independent relative permittivities.
            Lead elements cannot vary because that would change the port basis.

        Returns
        -------
        tuple
            Complex S entry and complex partial derivatives in cell order.
            Uses unconjugated Lorentz reciprocity with exp(-i omega t).
        """
        wavelength = _magnitude(wavelength, "m")
        indices = np.asarray(cells)
        if not self.ends or indices.ndim != 1 or not indices.size or indices.dtype.kind not in "iu" or indices.min() < 0 or indices.max() >= len(self.cells):
            raise ValueError("Provide interior tetrahedra of a two-port device.")
        if np.isin(self.cells[indices], np.concatenate(self.ends)).any():
            raise ValueError("Leave a fixed layer at both leads.")
        network = self.ports(wavelength=wavelength)
        if any(type(n) is not int or not 0 <= n < len(network.beta) for n in (incident, outgoing)):
            raise ValueError("Choose propagating port channels.")
        dofs = self.dofs[indices]
        k = 2 * np.pi / wavelength
        # A is complex symmetric. The outgoing unit-watt excitation
        # supplies the transpose solve needed by the adjoint.
        product = np.einsum("ni,nij,nj->n", network.fields[dofs, outgoing], self.mass[indices], network.fields[dofs, incident])
        return network.scattering[outgoing, incident], 1j * k * product / (4 * _MU * _C * self.port_eps[indices])

    def open_ports(self, *, wavelength, apertures, exterior_index=1.0, padding, pml_thickness, spacing, pml_strength=3.0, order=1):
        """Solve passive scalar leads with open transverse mode boundaries.

        Pass one dictionary per planar port with boundary facet indices
        (faces), target_index and optional count. Use straight uniform
        leads and enough exterior cladding for modal tails. The remaining
        side faces see a first-order radiation condition. All lengths are
        in metres. Only retained modes terminate the apertures. Check
        convergence with aperture extent, mode count, mesh and PML.
        """
        from .open_ports import solve_open_ports

        return solve_open_ports(volume=self, wavelength=wavelength, apertures=apertures, exterior_index=exterior_index, padding=padding, pml_thickness=pml_thickness, spacing=spacing, pml_strength=pml_strength, order=order)

    def ports(self, *, wavelength):
        """Solve propagating channels on uniform dielectric leads.

        Parameters
        ----------
        wavelength : float
            Vacuum wavelength in metres.

        Returns
        -------
        GuidedPorts
            Incoming columns and outgoing rows ordered by decreasing
            propagation constant within each port, first aperture first.
            left_count counts the first aperture. The remaining columns
            follow in aperture order, grouped by self.port_counts.
            Fields are global free-edge integrals per unit incident watt.
            Evanescent channels enter the admittance only. Degenerate
            eigenvectors may rotate within a modal pair. Leave straight
            uniform leads before any discontinuity. Positive, piecewise
            constant lossless dielectric loading uses a hybrid edge/nodal
            pencil. Evanescent pairs decay outward. Cutoff is rejected.
        """
        wavelength = _magnitude(wavelength, "m")
        if not self.ends or not 0 < wavelength < np.inf:
            raise ValueError("Specify port_axis and a positive vacuum wavelength")
        k = 2 * np.pi / wavelength
        axis = self.port_axis
        points = self.mesh.points
        edge_id = {tuple(pair): i for i, pair in enumerate(self.edges)}
        local = self.stiffness - k * k * self.mass
        rows = [np.broadcast_to(self.dofs[:, :, None], local.shape).ravel()]
        cols = [np.broadcast_to(self.dofs[:, None, :], local.shape).ravel()]
        entries = [local.ravel()]
        channels = []
        self.port_profiles = []
        i, j = np.triu_indices(3, 1)
        boundary = np.zeros(len(points), bool)
        boundary[np.concatenate(self.ends)] = True
        candidates = np.flatnonzero(boundary[self.cells].sum(1) >= 3)
        by_face = {}
        for local_face in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            triangles = self.cells[candidates][:, local_face]
            by_face.update(zip(map(tuple, triangles), candidates))
        for number, faces in enumerate(self.ends):
            material = self.port_eps[[by_face[tuple(f)] for f in faces]]
            if np.any(material.real <= 0) or np.any(material.imag):
                raise ValueError("Each port requires a positive lossless dielectric")
            material = material.real
            medium = k * k * material[0]
            pairs = faces[:, np.stack((i, j), axis=1)]
            edges = np.array([edge_id[tuple(pair)] for pair in pairs.reshape(-1, 2)]).reshape(-1, 3)
            active = np.unique(edges[self.phase[edges] != 0])
            if not 0 < len(active) <= 1200:
                raise ValueError("Resolve each port with 1–1200 interior edges")
            lookup = np.zeros(len(self.edges), int)
            lookup[active] = np.arange(len(active))
            verts = np.delete(points[faces], axis, axis=2) if axis is not None else (points[faces] - points[faces[0, 0]]) @ self.frames[number]
            X = verts[:, 1:] - verts[:, :1]
            area = abs(np.linalg.det(X)) / 2
            inverse = np.linalg.inv(X)
            grad = np.concatenate((-inverse.sum(axis=2, keepdims=True), inverse), axis=2).transpose(0, 2, 1)
            curl = 2 * (grad[:, i, 0] * grad[:, j, 1] - grad[:, i, 1] * grad[:, j, 0])
            trace_mass = np.zeros((len(faces), 3, 3))
            for q in np.eye(3) * 0.5 + 1 / 6:
                basis = q[i, None] * grad[:, j] - q[j, None] * grad[:, i]
                trace_mass += basis @ basis.transpose(0, 2, 1) / 3
            incidence = self.phase[edges]
            weight = area[:, None, None] * incidence[:, :, None] * incidence[:, None, :]
            ids = lookup[edges]
            metric = np.zeros((len(active), len(active)))
            stiffness = np.zeros_like(metric)
            np.add.at(metric, (ids[:, :, None], ids[:, None, :]), weight * trace_mass)
            np.add.at(stiffness, (ids[:, :, None], ids[:, None, :]), weight * curl[:, :, None] * curl[:, None, :])
            boundary = np.unique(pairs[incidence == 0])
            interior = np.setdiff1d(faces, boundary)
            size = len(interior)
            if np.all(material == material[0]):
                inv = np.linalg.inv(np.linalg.cholesky(metric))
                spectrum, basis = np.linalg.eigh(inv @ stiffness @ inv.T)
                # Gradient fields are the curl kernel. Resolve their TM cutoff
                # with the scalar Dirichlet pencil on interior port vertices.
                if size >= len(spectrum) or spectrum[size] <= 1e-11 * spectrum[-1]:
                    raise ValueError("Multiply connected ports require a TEM basis")
                transverse = inv.T @ basis[:, size:]
                cutoff = spectrum[size:]
                if size:
                    nodes, idx = np.unique(faces, return_inverse=True)
                    idx = idx.reshape(-1, 3)
                    scalar = np.zeros((len(nodes), len(nodes)))
                    np.add.at(scalar, (idx[:, :, None], idx[:, None, :]), area[:, None, None] * (np.ones((3, 3)) + np.eye(3)) / 12)
                    ids = np.searchsorted(nodes, interior)
                    D = np.zeros((len(active), len(nodes)))
                    D[np.arange(len(active)), np.searchsorted(nodes, self.edges[active, 0])] = -1
                    D[np.arange(len(active)), np.searchsorted(nodes, self.edges[active, 1])] = 1
                    D = D[:, ids]
                    inv = np.linalg.inv(np.linalg.cholesky(scalar[np.ix_(ids, ids)]))
                    roots, scalar_modes = np.linalg.eigh(inv @ D.T @ metric @ D @ inv.T)
                    longitudinal = D @ inv.T @ scalar_modes / np.sqrt(roots)
                    transverse = np.column_stack((transverse, longitudinal))
                    cutoff = np.r_[cutoff, roots]
                if np.min(abs(medium - cutoff)) < medium * 1e-10:
                    raise ValueError("Move away from cutoff")
                beta = np.sqrt((medium - cutoff).astype(complex))
                admittance = beta.copy()
                if size:
                    admittance[-size:] = medium / beta[-size:]
                transverse *= np.sign(transverse[np.argmax(abs(transverse), axis=0), np.arange(len(active))])
                traces = metric @ transverse
                radiation = (traces * admittance) @ traces.T
            else:
                # Eliminate Ez = i beta u from the mixed edge/nodal port
                # pencil. The resulting flux metric need not be positive
                # for evanescent modes, so a Cholesky reduction is invalid.
                dielectric = np.zeros_like(metric)
                np.add.at(dielectric, (ids[:, :, None], ids[:, None, :]), weight * trace_mass * material[:, None, None])
                flux = metric.copy()
                if size:
                    nodes, idx = np.unique(faces, return_inverse=True)
                    idx = idx.reshape(-1, 3)
                    scalar = np.zeros((len(nodes), len(nodes)))
                    np.add.at(scalar, (idx[:, :, None], idx[:, None, :]), (area * material)[:, None, None] * (np.ones((3, 3)) + np.eye(3)) / 12)
                    keep = np.searchsorted(nodes, interior)
                    D = np.zeros((len(active), len(nodes)))
                    D[np.arange(len(active)), np.searchsorted(nodes, self.edges[active, 0])] = -1
                    D[np.arange(len(active)), np.searchsorted(nodes, self.edges[active, 1])] = 1
                    D = D[:, keep]
                    coupling = metric @ D
                    longitudinal = D.T @ coupling - k * k * scalar[np.ix_(keep, keep)]
                    flux -= coupling @ np.linalg.solve(longitudinal, coupling.T)
                operator = k * k * dielectric - stiffness
                roots, vectors = np.linalg.eig(np.linalg.solve(flux, operator))
                if np.min(abs(roots)) < k * k * 1e-10:
                    raise ValueError("Move away from cutoff")
                # Complex evanescent roots occur in conjugate pairs. Select
                # outward decay on both and retain them in the full DtN map.
                beta = np.sqrt(roots.astype(complex))
                beta[beta.imag < 0] *= -1
                radiation = np.linalg.solve(vectors.T, ((flux @ vectors) * beta).T).T
                if np.linalg.norm(radiation - radiation.T) > 1e-7 * np.linalg.norm(radiation):
                    raise ValueError("Ill-conditioned port eigensystem.")
                cutoff = np.where(roots.imag == 0, medium - roots.real, np.inf)
                transverse = vectors.real.copy()
                for column in np.flatnonzero(cutoff < medium):
                    same = np.flatnonzero(abs(cutoff[:column] - cutoff[column]) < 1e-9 * k * k)
                    field = transverse[:, column]
                    if len(same):
                        block = transverse[:, same]
                        field -= block @ (block.T @ flux @ field)
                    norm2 = field @ flux @ field
                    if norm2 <= 1e-12 * np.linalg.norm(flux, ord=np.inf):
                        raise ValueError("Ill-conditioned modal power basis.")
                    field *= np.sign(field[np.argmax(abs(field))]) / np.sqrt(norm2)
                traces = flux @ transverse
                admittance = beta
            dofs = self.map[active]
            rows.append(np.repeat(dofs, len(dofs)))
            cols.append(np.tile(dofs, len(dofs)))
            entries.append((-1j * radiation).ravel())
            modes = np.argsort(cutoff)
            modes = modes[cutoff[modes] < medium]
            if not len(modes):
                raise ValueError("Guide is below cutoff")
            profiles = transverse[:, modes]
            self.port_profiles.append((profiles, metric @ profiles))
            channels.append((dofs, traces[:, modes], beta[modes].real, admittance[modes].real))
        beta = np.concatenate([p[2] for p in channels])
        admittance = np.concatenate([p[3] for p in channels])
        split = len(channels[0][2])
        trace = np.zeros((self.size, len(beta)))
        self.port_counts = tuple(len(p[2]) for p in channels)
        offset = 0
        for dofs, traces, propagation, _ in channels:
            trace[dofs, offset : offset + len(propagation)] = traces
            offset += len(propagation)
        norm = np.sqrt(2 * _MU * _C * k / admittance)
        matrix = SparseMatrix.from_coo(size=self.size, rows=np.concatenate(rows), columns=np.concatenate(cols), values=np.concatenate(entries))
        rhs = -2j * trace * (admittance * norm)
        fields = matrix.solve(rhs=rhs)
        residuals = np.linalg.norm(matrix @ fields - rhs, axis=0) / np.linalg.norm(rhs, axis=0)
        S = trace.T @ fields / norm[:, None] - np.eye(len(beta))
        return GuidedPorts(S, split, beta, fields, residuals)


def radial_stretch(*, points, centre, radius, depth, strength=1.0) -> np.ndarray:
    """Return spherical absorbing-layer Jacobians for supplied cell centres.

    Parameters
    ----------
    points, centre : array_like
        Locations (T,3) and sphere centre (3,) in metres.
    radius, depth : float
        Inner radius and reference thickness in metres. Outside radius
        the imaginary radial derivative grows quadratically with depth.
    strength : float
        Dimensionless imaginary stretch at the reference thickness.

    Returns
    -------
    ndarray
        Complex transformation Jacobians (T,3,3). Test sensitivity to
        thickness, outer boundary and mesh before interpreting radiative Q.
    """
    points = _magnitude(points, "m")
    centre = _magnitude(centre, "m")
    radius = _magnitude(radius, "m")
    depth = _magnitude(depth, "m")
    strength = _magnitude(strength, "dimensionless")
    xyz = _real(values=points, name="points")
    origin = _real(values=centre, name="centre")
    if xyz.ndim != 2 or xyz.shape[1] != 3 or origin.shape != (3,) or not (0 < radius < np.inf and 0 < depth < np.inf and 0 < strength < np.inf):
        raise ValueError("Check radial layer parameters")
    r = np.linalg.norm(xyz - origin, axis=1)
    unit = (xyz - origin) / np.maximum(radius, r)[:, None]
    u = np.maximum(0, r - radius) / depth
    tangential = 1 + 1j * strength * depth * u**3 / (3 * np.maximum(radius, r))
    radial = 1 + 1j * strength * u**2
    return tangential[:, None, None] * np.eye(3) + (radial - tangential)[:, None, None] * unit[:, :, None] * unit[:, None, :]


def gaussian_sheet(*, mesh, centre, normal, polarization, waist, thickness, amplitude) -> np.ndarray:
    """Return a bidirectional Gaussian source sheet as cell current density.

    Parameters
    ----------
    mesh : FunctionSpace
        Tetrahedral domain in metres.
    centre, normal, polarization : array_like
        Waist centre (m), unit normal and transverse unit current direction.
    waist, thickness : float
        1/e amplitude radius and slab thickness in metres.
    amplitude : complex
        Peak integrated sheet current in A/m.

    Returns
    -------
    ndarray
        Centroid approximation (T,3) in A/m², emitting to both sides.
    """
    centre = _magnitude(centre, "m")
    waist = _magnitude(waist, "m")
    thickness = _magnitude(thickness, "m")
    amplitude = _magnitude(amplitude, "A/m")
    vectors = _real(values=[centre, normal, polarization], name="sheet frame")
    if vectors.shape != (3, 3) or mesh.points.shape[1] != 3 or not np.allclose(vectors[1:] @ vectors[1:].T, np.eye(2)) or not (0 < waist < np.inf and 0 < thickness < np.inf and np.isfinite(amplitude)):
        raise ValueError("Check waist, thickness and orthogonal unit directions")
    delta = mesh.points[mesh.cells].mean(1) - vectors[0]
    depth = delta @ vectors[1]
    transverse = delta - depth[:, None] * vectors[1]
    envelope = np.exp(-np.sum(transverse**2, axis=1) / waist**2) * (abs(depth) < thickness / 2)
    if not envelope.any():
        raise ValueError("Resolve the current sheet with the mesh")
    return (amplitude / thickness) * envelope[:, None] * vectors[2]
