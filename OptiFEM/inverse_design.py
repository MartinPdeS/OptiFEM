"""Reciprocal electromagnetic adjoints for planar guided devices."""

from dataclasses import dataclass
import numpy as np
from .photonics import PlanarMaxwell
from .space import SparseMatrix
from .core.arrays import _magnitude, _real


@dataclass(frozen=True)
class PortDesign:
    """Raw design variables, smoothed fill fractions, objective history and final power columns."""

    variables: np.ndarray
    density: np.ndarray
    history: tuple
    powers: np.ndarray


class PortOptimizer:
    """Minimize weighted port power errors over fabrication scenarios.

    Parameters
    ----------
    mesh : FunctionSpace
        Linear triangular mesh in metres with fixed x-normal leads.
    design : array_like
        Boolean design mask per cell excluding both leads.
    background : array_like
        Fixed relative permittivity outside the design region. Inside
        the region it defines the low-index material.
    material : float
        Relative permittivity at unit fill.
    wavelengths : array_like
        Positive vacuum wavelengths in metres.
    targets : dict
        Outgoing channel indices mapped to target power fractions. A scalar
        applies at every wavelength. A vector gives one fraction per wavelength
        in input order. Fabrication scenarios share the same targets.
    incident : int
        Input channel counting from zero.
    radius : float
        Linear density filter radius in metres. Smooths the design
        without guaranteeing a minimum printable feature.
    variations : array_like
        Additive permittivity errors at full fill.
    aggregation : {"mean", "worst", "rms"}
        RMS uses the root mean square of per-scenario mean squared
        errors to emphasize poor designs without a worst-case switch.
        Reduce squared power errors across sampled scenarios. Worst uses
        the first active gradient at a tie and may stall at a kink.
    """

    def __init__(self, *, mesh, design, background, material, wavelengths, targets, incident=0, radius=0.0, variations=(0.0,), aggregation="mean"):
        wavelengths = _magnitude(wavelengths, "m")
        radius = _magnitude(radius, "m")
        material = _magnitude(material, "dimensionless")
        background = _magnitude(background, "dimensionless")
        variations = _magnitude(variations, "dimensionless")
        mask = np.asarray(design)
        self.mesh = mesh
        self.background = np.broadcast_to(_real(values=background, name="background"), (len(mesh.cells),)).copy()
        self.waves = _real(values=wavelengths, name="wavelengths")
        variation = _real(values=variations, name="variations")
        if mask.dtype.kind != "b" or mask.shape != self.background.shape or not mask.any() or not 0 <= radius < np.inf:
            raise ValueError("Check design mask and radius")
        if any(v.ndim != 1 or not v.size for v in (self.waves, variation)) or min(self.waves) <= 0 or not np.isfinite(material) or min(variation) + material <= 0 or np.min(self.background) <= 0:
            raise ValueError("Check media and design scenarios")
        if not targets or type(incident) is not int or incident < 0 or any(type(i) is not int or i < 0 for i in targets):
            raise ValueError("Specify input and output power targets")
        if aggregation not in ("mean", "worst", "rms"):
            raise ValueError("Choose mean, rms or worst scenario aggregation.")
        self.aggregation = aggregation
        self.incident = incident
        self.targets = {}
        for channel, target in targets.items():
            values = _real(values=target, name="target power")
            if values.shape not in ((), self.waves.shape) or np.any((values < 0) | (values > 1)):
                raise ValueError("Provide a power fraction or one per wavelength for each channel.")
            self.targets[channel] = float(values) if not values.ndim else values.copy()
        self.mask = mask.copy()
        self.scenarios = material + variation
        self.cells = mesh.cells[mask]
        x = mesh.points[:, 0]
        if np.any((x[self.cells] == x.min()).sum(1) >= 2) or np.any((x[self.cells] == x.max()).sum(1) >= 2):
            raise ValueError("Keep the port traces fixed")
        self.filter = None
        if radius:
            sites = mesh.points[self.cells].mean(1)
            bins = np.floor((sites - sites.min(0)) / radius).astype(np.int64)
            buckets = {}
            for i, index in enumerate(bins):
                buckets.setdefault(tuple(index), []).append(i)
            rows, columns, weights = [], [], []
            areas = mesh.measures[mask]
            for i, (xbin, ybin) in enumerate(bins):
                near = np.array([j for a in range(xbin - 1, xbin + 2) for b in range(ybin - 1, ybin + 2) for j in buckets.get((a, b), ())])
                distances = np.linalg.norm(sites[near] - sites[i], axis=1)
                inside = distances < radius
                indices = near[inside]
                kernel = (1 - distances[inside] / radius) * areas[indices]
                rows.append(np.full(len(indices), i))
                columns.append(indices)
                weights.append(kernel / kernel.sum())
            self.filter = SparseMatrix.from_coo(size=len(sites), rows=np.concatenate(rows), columns=np.concatenate(columns), values=np.concatenate(weights))

    def evaluate(self, *, variables):
        """Return mean squared power error, gradient and per-scenario powers.

        Parameters
        ----------
        variables : array_like
            One fill fraction in [0,1] per design cell.

        Returns
        -------
        tuple
            Scalar loss, raw variable gradient and target powers with
            one row per wavelength and material combination.
        """
        raw = _real(values=variables, name="variables")
        if raw.shape != (len(self.cells),) or np.any((raw < 0) | (raw > 1)):
            raise ValueError("Provide one fill fraction per design cell")
        density = self.filter @ raw if self.filter is not None else raw
        scores = []
        gradient = np.zeros_like(raw)
        loss = 0.0
        for wave_index, wavelength in enumerate(self.waves):
            for high in self.scenarios:
                eps = self.background.copy()
                contrast = high - eps[self.mask]
                eps[self.mask] += density * contrast
                ports = PlanarMaxwell(mesh=self.mesh, permittivity=eps).ports(wavelength=wavelength)
                if max(self.incident, *self.targets) >= len(ports.beta):
                    raise ValueError("A requested channel is below cutoff")
                forward = ports.fields[self.cells, self.incident]
                scenario_gradient = np.zeros_like(raw)
                scenario_loss = 0.0
                powers = []
                for output, target in self.targets.items():
                    if isinstance(target, np.ndarray):
                        target = target[wave_index]
                    amplitude = ports.scattering[output, self.incident]
                    power = abs(amplitude) ** 2
                    powers.append(power)
                    scenario_loss += (power - target) ** 2
                    # The complex-symmetric weak form uses the reciprocal
                    # excitation without conjugating its internal field.
                    reverse = ports.fields[self.cells, output]
                    overlap = (np.sum(forward * reverse, axis=1) + forward.sum(1) * reverse.sum(1)) * self.mesh.measures[self.mask] / 12
                    derivative = 1j * (2 * np.pi / wavelength) / (4 * 376.730313668) * overlap * contrast
                    scenario_gradient += 4 * (power - target) * np.real(amplitude.conjugate() * derivative)
                if self.aggregation == "mean":
                    loss += scenario_loss
                    gradient += scenario_gradient
                elif self.aggregation == "rms":
                    loss += scenario_loss**2
                    gradient += scenario_loss * scenario_gradient
                elif not scores or scenario_loss > loss:
                    loss, gradient = scenario_loss, scenario_gradient
                scores.append(powers)
        if self.aggregation == "rms":
            loss = np.sqrt(loss / len(scores))
            if loss:
                gradient /= len(scores) * loss
        if self.filter is not None:
            gradient = gradient @ self.filter
        scale = (len(scores) if self.aggregation == "mean" else 1) * len(self.targets)
        return float(loss / scale), gradient / scale, np.array(scores)

    def optimize(self, *, initial, iterations=10, checkpoint=None, max_fill=1.0):
        """Use projected gradient descent and a decreasing-loss line search.

        Parameters
        ----------
        initial : array_like
            Raw fill fractions. Pass a previous design's variables to resume.
        iterations : int
            Maximum number of accepted steps.
        checkpoint : callable, optional
            Called with a PortDesign for each accepted state including the seed.
        max_fill : float
            Upper bound on area-weighted filtered material fraction, in (0,1].
            Infeasible seeds and trial designs are projected onto the
            box and volume constraints by scalar bisection.

        Returns
        -------
        PortDesign
            Final state with the full accepted objective history.
        """
        if type(iterations) is not int or iterations < 0:
            raise ValueError("Use a nonnegative iteration count")
        if not 0 < max_fill <= 1:
            raise ValueError("Specify a fill limit in (0,1].")
        weights = self.mesh.measures[self.mask]
        weights = weights / weights.sum()
        if self.filter is not None:
            weights = weights @ self.filter

        def project(values):
            """Euclidean projection onto a box intersected by one half-space."""
            clipped = np.clip(values, 0, 1)
            if max_fill == 1 or weights @ clipped <= max_fill:
                return clipped
            low, high = 0.0, max(values / weights)
            for _ in range(55):
                middle = 0.5 * (low + high)
                if weights @ np.clip(values - middle * weights, 0, 1) > max_fill:
                    low = middle
                else:
                    high = middle
            return np.clip(values - high * weights, 0, 1)

        variables = _real(values=initial, name="initial").copy()
        if variables.shape != weights.shape or np.any((variables < 0) | (variables > 1)):
            raise ValueError("Provide one fill fraction per design cell")
        variables = project(variables)
        loss, gradient, powers = self.evaluate(variables=variables)
        history = []
        for iteration in range(iterations + 1):
            history.append(loss)
            density = self.filter @ variables if self.filter is not None else variables.copy()
            state = PortDesign(variables.copy(), density, tuple(history), powers.copy())
            if checkpoint is not None:
                checkpoint(state)
            maximum = np.max(abs(gradient))
            if iteration == iterations or maximum < 1e-14:
                break
            for scale in 0.25 * 0.5 ** np.arange(12):
                trial = project(variables - scale * gradient / maximum)
                candidate, slope, result = self.evaluate(variables=trial)
                if candidate < loss:
                    variables, loss, gradient, powers = trial, candidate, slope, result
                    break
            else:
                break
        return state


class TwoMeshPortOptimizer(PortOptimizer):
    """Optimize coarse fabrication scenarios and a refined nominal solve.

    Design variables, filtering and fill constraints live on the original
    mesh. Each refined child inherits its parent's density. Power columns
    report the original scenarios. The objective weights the two meshes
    equally. A separate holdout grid is needed for independent validation.
    """

    def __init__(self, *, material, **options):
        super().__init__(material=material, **options)
        fine = self.mesh.refine(marked=np.ones(len(self.mesh.cells), dtype=bool))
        if len(fine.points) > 1800:
            raise ValueError("Reduce the design resolution to at most 1800 refined nodes.")
        parents = fine.parent_cells
        selected = self.mask[parents]
        self.parent = np.searchsorted(np.flatnonzero(self.mask), parents[selected])
        self.refined = PortOptimizer(mesh=fine, design=selected, background=self.background[parents], material=material, wavelengths=self.waves, incident=self.incident, targets=self.targets, aggregation=self.aggregation)
        for wavelength in self.waves:
            coarse = PlanarMaxwell(mesh=self.mesh, permittivity=self.background).ports(wavelength=wavelength)
            checked = PlanarMaxwell(mesh=fine, permittivity=self.background[parents]).ports(wavelength=wavelength)
            if checked.left_count != coarse.left_count or len(checked.beta) != len(coarse.beta):
                raise ValueError("Mode count changes under refinement. Move away from cutoff.")

    def evaluate(self, *, variables):
        """Apply the transpose of the child-to-parent density map."""
        loss, gradient, powers = super().evaluate(variables=variables)
        density = self.filter @ variables if self.filter is not None else np.asarray(variables)
        fine, derivatives, _ = self.refined.evaluate(variables=np.clip(density[self.parent], 0, 1))
        grouped = np.bincount(self.parent, weights=derivatives, minlength=len(density))
        pullback = grouped @ self.filter if self.filter is not None else grouped
        return float(0.5 * (loss + fine)), 0.5 * (gradient + pullback), powers
