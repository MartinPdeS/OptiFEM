"""Sparse physical-radius filtering with a prescribed volume fraction."""

from itertools import product
import numpy as np
from .core.arrays import _real


class DensityFilter:
    """Filter 1D–3D design sites and project to a fixed material budget.

    Coordinates and radius use the same physical unit. Optional positive
    volumes weight both the cone filter and the material constraint.
    Restrict sites to the design region. Fixed material stays outside it.
    """

    def __init__(self, *, points, radius, volumes=None):
        sites = _real(values=points, name="points")
        n = len(sites) if sites.ndim == 2 else 0
        if not n or not 1 <= sites.shape[1] <= 3 or not 0 < radius < np.inf:
            raise ValueError("Check design coordinates and positive radius")
        weights = np.ones(n) if volumes is None else _real(values=volumes, name="volumes")
        if weights.shape != (n,) or np.any(weights <= 0):
            raise ValueError("Expected one positive volume per design site")
        self.mass = weights / weights.sum()
        bins = {}
        keys = np.floor((sites - sites.min(axis=0)) / radius).astype(np.int64)
        for i, k in enumerate(keys):
            bins.setdefault(tuple(k), []).append(i)
        offsets = np.array(list(product((-1, 0, 1), repeat=sites.shape[1])))
        rows, cols, kernel = [], [], []
        for key, group in bins.items():
            nearby = np.array([i for k in offsets + key for i in bins.get(tuple(k), ())])
            for i in group:
                distances = np.linalg.norm(sites[nearby] - sites[i], axis=1)
                inside = distances < radius
                j = nearby[inside]
                w = (1 - distances[inside] / radius) * self.mass[j]
                rows.extend([i] * len(j))
                cols.extend(j)
                kernel.extend(w / w.sum())
        self.rows = np.asarray(rows)
        self.cols = np.asarray(cols)
        self.kernel = np.asarray(kernel)

    def project(self, *, parameters, fill, sharpness=1.0):
        """Return densities and the exact transpose action on density loads.

        The shared logit shift enforces the volume even for nonuniform meshes.
        Increase sharpness gradually for a more binary design.
        """
        p = _real(values=parameters, name="parameters")
        if p.shape != self.mass.shape or not 0 < fill < 1 or not 0 < sharpness < np.inf:
            raise ValueError("Check design variables, fractional budget and sharpness")
        logits = sharpness * np.bincount(self.rows, weights=self.kernel * p[self.cols])
        low, high = -logits.max() - 50, 50 - logits.min()
        for _ in range(64):
            shift = (low + high) / 2
            rho = np.exp(-np.logaddexp(0, -logits - shift))
            if self.mass @ rho < fill:
                low = shift
            else:
                high = shift
        slope = sharpness * rho * (1 - rho)
        norm = self.mass @ slope
        if norm <= np.finfo(float).eps or abs(self.mass @ rho - fill) > 1e-12:
            raise ValueError("Projection saturated. Reduce sharpness or parameter range.")

        def pullback(load):
            g = _real(values=load, name="density gradient")
            if g.shape != rho.shape:
                raise ValueError("Provide one gradient per design site")
            local = slope * (g - self.mass * ((g @ slope) / norm))
            return np.bincount(self.cols, weights=self.kernel * local[self.rows])

        return rho, pullback

    def minimize(self, *, evaluate, fill, stages=(1.0, 2.0, 4.0), iterations=10, offsets=None, initial=None, tolerance=1e-7):
        """Optimize a density objective with continuation in projection sharpness.

        evaluate(rho) returns a scalar loss and its total derivative with
        respect to each physical density. All scenarios preserve fill.
        Each stage uses at most iterations accepted steps. Initial values
        and optional fabrication offsets are logits in [-5,5]. The next
        stage starts at the nominal density of the previous optimum.
        Each returned pair contains nominal density and a DesignResult
        whose objective includes the worst fabrication offset. Recheck
        the nominal response on a finer analysis mesh before acceptance.
        """
        from .optimization import optimize_design

        schedule = _real(values=stages, name="stages")
        if schedule.ndim != 1 or not schedule.size or schedule[0] <= 0 or np.any(np.diff(schedule) <= 0):
            raise ValueError("Provide increasing positive projection sharpness values")
        start = np.zeros_like(self.mass) if initial is None else _real(values=initial, name="initial")
        bounds = np.tile([-5.0, 5.0], (len(self.mass), 1))
        results = []
        for beta in schedule:

            def objective(parameters, sharpness=beta):
                rho, back = self.project(parameters=parameters, fill=fill, sharpness=sharpness)
                value, gradient = evaluate(rho)
                return value, back(gradient)

            result = optimize_design(evaluate=objective, initial=start, bounds=bounds, offsets=offsets, iterations=iterations, tolerance=tolerance)
            density, _ = self.project(parameters=result.parameters, fill=fill, sharpness=beta)
            results.append((density, result))
            if len(results) < len(schedule):
                start = result.parameters * (beta / schedule[len(results)])
        return tuple(results)
