"""Named fixed-point fields, nonlinear feedback and simplex transfer."""

from collections.abc import Mapping
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import MappingProxyType
import numpy as np
from .core.arrays import _magnitude, _numeric
from ._native import ConvergenceError


@dataclass(frozen=True)
class CoupledState:
    """Accepted fields, time in seconds and per-iteration scaled defects."""

    fields: dict
    time: float
    history: tuple


def _locate(*, source, points):
    """Locate a batch of points by recursive simplex bounding-box filtering."""
    dimension = source.points.shape[1]
    cell_ids = np.empty(len(points), int)
    weights = np.empty((len(points), dimension + 1))
    vertices = source.points[source.cells]
    origin = vertices[:, 0]
    inverse = np.linalg.inv(vertices[:, 1:] - origin[:, None])
    # Partition queries along their longest normalized axis. A simplex
    # crossing a split must remain a candidate in both children.
    low = vertices.min(axis=1)
    high = vertices.max(axis=1)
    span = high.max(axis=0) - low.min(axis=0)
    margin = 1e-9 * span
    pending = [(np.arange(len(points)), np.arange(len(vertices)))]
    while pending:
        indices, candidates = pending.pop()
        queries = points[indices]
        lower = queries.min(axis=0) - margin
        upper = queries.max(axis=0) + margin
        candidates = candidates[np.all((high[candidates] >= lower) & (low[candidates] <= upper), axis=1)]
        if not len(candidates):
            raise ValueError("Target node outside source mesh")
        if len(indices) > 1 and len(candidates) * len(indices) > 4096:
            axis = np.argmax((upper - lower) / span)
            middle = len(indices) // 2
            ordered = indices[np.argpartition(queries[:, axis], middle)]
            pending.extend(((ordered[:middle], candidates), (ordered[middle:], candidates)))
            continue
        local = np.einsum("qti,tij->qtj", queries[:, None] - origin[candidates], inverse[candidates])
        inside = (local.min(axis=2) >= -1e-10) & (local.sum(axis=2) <= 1 + 1e-10)
        if not inside.any(axis=1).all():
            raise ValueError("Target node outside source mesh")
        selected = inside.argmax(axis=1)
        cell_ids[indices] = candidates[selected]
        weights[indices, 1:] = local[np.arange(len(indices)), selected]
        weights[indices, 0] = 1 - weights[indices, 1:].sum(axis=1)

    return cell_ids, weights


class FieldTransfer:
    """Cache barycentric transfer between overlapping P1 simplex meshes.

    Parameters
    ----------
    source, target : FunctionSpace
        Meshes in metres. All target nodes must lie in the source domain.
        The transpose maps integrated nodal loads back conservatively.
    """

    def __init__(self, *, source, target):
        dimension = source.points.shape[1]
        if source.order != 1 or target.order != 1 or target.points.shape[1] != dimension:
            raise ValueError("Use linear meshes of equal dimension")
        self.size = len(source.points)
        indices, self.weights = _locate(source=source, points=target.points)
        self.nodes = source.cells[indices]
        self._source_mass = source.integral_weights()
        self._target_mass = target.integral_weights()

    def conservative_density(self, *, values):
        """Deposit target nodal densities onto the source using lumped masses.

        Parameters
        ----------
        values : array_like, shape (M, ...)
            Density on the target grid, for example absorbed power in W/m³.

        Returns
        -------
        ndarray
            Source-grid density with the same integral and first moments.
            Sparse samples may give a noisy distribution on a finer grid.
        """
        data = _numeric(values=values, name="density")
        if not data.ndim or len(data) != len(self.nodes):
            raise ValueError("Expected one density per target node")
        shape = (-1,) + (1,) * (data.ndim - 1)
        return self.transpose(loads=data * self._target_mass.reshape(shape)) / self._source_mass.reshape(shape)

    def apply(self, *, values):
        """Interpolate scalar or vector nodal values (N, ...) to target nodes."""
        data = _numeric(values=values, name="values")
        if not data.ndim or len(data) != self.size:
            raise ValueError("Expected one value per source node")
        return np.einsum("ij,ij...->i...", self.weights, data[self.nodes])

    def transpose(self, *, loads):
        """Return source loads preserving discrete work for target loads (M, ...)."""
        data = _numeric(values=loads, name="loads")
        if not data.ndim or len(data) != len(self.nodes):
            raise ValueError("Expected one load per target node")
        result = np.zeros((self.size, *data.shape[1:]), dtype=data.dtype)
        np.add.at(result, self.nodes, np.einsum("ij,i...->ij...", self.weights, data))
        return result


class CoupledSystem:
    """Connect named real or complex response maps in insertion order.

    Parameters
    ----------
    responses : dict
        Each callback accepts (fields, previous, time, dt) and returns its
        updated scalar or array. Use the same units as its initial value.
        Time and step are seconds. For steady problems dt is None.
        Callbacks may evaluate nonlinear material laws and transfer fields.
        They must support repeated evaluations and rejected steps.
        Use complex initial values for complex response fields.
    meshes : dict, optional
        Assign meshes to nodal fields sharing a domain. Each response
        receives all meshed fields interpolated onto its own mesh.
        Unmeshed inputs keep their original layout. Use FieldTransfer.transpose
        explicitly for integrated loads.
    dependencies : mapping, optional
        Receiver to {input field: expected unit}. An explicit graph exposes
        just those inputs and the receiving field itself. Cycles retain
        declaration order within each strongly connected component.
    units : mapping, optional
        Output unit string per field. Dependency labels must match exactly.
        Pint initial fields and response outputs convert to these units.
        Callbacks receive and results store numeric magnitudes.
    conservative : sequence of (str, str)
        Directed (producer, receiver) links for volumetric density transfer.
        All producer nodes must lie in the receiver mesh.
    workers : int
        Independent blocks may run concurrently. Callbacks must then be
        thread-safe. Defaults to one. Nested native parallelism is independent.
    """

    def __init__(self, *, responses, meshes=None, dependencies=None, units=None, workers=1, conservative=()):
        if not responses or not all(isinstance(k, str) and callable(v) for k, v in responses.items()):
            raise ValueError("Name each field and provide its response")
        self.responses = dict(responses)
        if type(workers) is not int or workers < 1:
            raise ValueError("Provide a positive worker count")
        self.workers = workers
        self.dependencies = None
        self.units = dict(units or {})
        self.stages = tuple((key,) for key in responses)
        if dependencies is not None:
            if set(dependencies) != set(responses) or set(units or {}) != set(responses) or not all(isinstance(v, str) and v for v in units.values()):
                raise ValueError("Declare inputs and output units for every field")
            self.dependencies = {}
            for key, sources in dependencies.items():
                if not isinstance(sources, dict) or any(source not in responses or units[source] != unit for source, unit in sources.items()):
                    raise ValueError(f"Unknown input or incompatible unit for {key}")
                self.dependencies[key] = frozenset(sources) | {key}
            # Reachability identifies feedback groups. Schedule one member
            # per group at a time so feedback remains Gauss-Seidel.
            reach = {key: set(sources) for key, sources in self.dependencies.items()}
            for pivot in responses:
                for sources in reach.values():
                    if pivot in sources:
                        sources.update(reach[pivot])
            stages = []
            remaining = set(responses)
            while remaining:
                ready = []
                for key in responses:
                    if key not in remaining:
                        continue
                    group = {name for name in reach[key] if key in reach[name]}
                    if (reach[key] - group) & remaining or group.intersection(ready):
                        continue
                    ready.append(key)
                stages.append(tuple(ready))
                remaining.difference_update(ready)
            self.stages = tuple(stages)
        elif units is not None:
            raise ValueError("Specify dependencies with output units")
        self.meshes = dict(meshes or {})
        if self.meshes.keys() - self.responses.keys():
            raise ValueError("Provide meshes only for named fields")
        self.conservative = frozenset(tuple(link) for link in conservative)
        for producer, receiver in self.conservative:
            if producer not in self.meshes or receiver not in self.meshes or producer == receiver or (self.dependencies is not None and producer not in self.dependencies[receiver]):
                raise ValueError("Conservative links require a declared producer and receiver with meshes")
        self.transfers = {}
        cache = {}
        for name, target in self.meshes.items():
            maps = self.transfers[name] = {}
            for key, source in self.meshes.items():
                if source is target or (self.dependencies is not None and key not in self.dependencies[name]):
                    continue
                pair = (target, source) if (key, name) in self.conservative else (source, target)
                if pair not in cache:
                    cache[pair] = FieldTransfer(source=pair[0], target=pair[1])
                maps[key] = cache[pair]

    def _inputs(self, *, fields, key):
        """Map nodal fields to a receiving physics block."""
        if self.dependencies is not None:
            fields = {name: fields[name] for name in self.dependencies[key]}
        if not self.transfers.get(key):
            return MappingProxyType(fields)
        local = dict(fields)
        for name, transfer in self.transfers[key].items():
            local[name] = transfer.conservative_density(values=fields[name]) if (name, key) in self.conservative else transfer.apply(values=fields[name])
            local[name].flags.writeable = False
        return MappingProxyType(local)

    def solve(self, *, initial, method="segregated", rtol=1e-7, atol=1e-10, relaxation=1.0, iterations=50, time=0.0, dt=None):
        """Solve a steady state or one implicit step with frozen previous fields.

        Parameters
        ----------
        initial : dict
            Starting fields and previous accepted state for a time step.
        method : str
            'segregated' for sequential updates or 'newton' for a dense
            finite-difference Jacobian of up to 256 real unknowns.
            'newton_krylov' applies the coupled Jacobian by directional
            differences with a 24-vector GMRES space and backtracking.
            Responses must be deterministic and differentiable on the
            probe neighborhood. No dense Jacobian or SciPy is required.
            'anderson' accelerates simultaneous fixed-point updates with
            up to five differences and per-field tolerance scaling.
        rtol, atol : float or mapping
            Scalars apply to all fields. Mappings must name every field.
            Relative and absolute infinity-norm tolerances per field.
        relaxation : float
            Damping in (0, 1].
        iterations : int
            Maximum accepted-state checks, including the initial state.
        time, dt : float
            End time and optional step length in seconds.

        Returns
        -------
        CoupledState
            Each normalized field defect must reach one or less.
        """
        if initial.keys() != self.responses.keys() or method not in ("newton", "segregated", "anderson", "newton_krylov"):
            raise ValueError("Match initial fields and choose newton, newton_krylov, anderson or segregated")
        absolute = dict(atol) if isinstance(atol, Mapping) else dict.fromkeys(initial, atol)
        relative = dict(rtol) if isinstance(rtol, Mapping) else dict.fromkeys(initial, rtol)
        for limits, bound in ((absolute, np.inf), (relative, 1)):
            if limits.keys() != initial.keys() or any(isinstance(v, bool) or not isinstance(v, (float, int, np.floating, np.integer)) or not 0 < v < bound for v in limits.values()):
                raise ValueError("Supply finite positive tolerances for every field with relative tolerances below one")
        if not (0 < relaxation <= 1 and type(iterations) is int and iterations > 0 and np.isfinite(time) and (dt is None or 0 < dt < np.inf)):
            raise ValueError("Invalid coupled solve controls")
        frozen = {key: _numeric(values=_magnitude(initial[key], self.units.get(key)), name=key).copy() for key in self.responses}
        for array in frozen.values():
            if not array.size:
                raise ValueError("Empty field")
            array.flags.writeable = False
        for key, mesh in self.meshes.items():
            if frozen[key].shape[:1] != (len(mesh.points),):
                raise ValueError(f"Expected nodal values for {key}")
        previous = {key: self._inputs(fields=frozen, key=key) for key in frozen}
        vector = np.concatenate([a.ravel().view(float) for a in frozen.values()])
        if method == "newton" and len(vector) > 256:
            raise ValueError("Use segregated iteration or newton_krylov for more than 256 unknowns")
        offsets = np.cumsum([0] + [a.nbytes // 8 for a in frozen.values()])
        history = []

        def evaluate(candidate):
            """Compute a complete sweep without modifying accepted history."""
            fields = {key: candidate[offsets[i] : offsets[i + 1]].view(a.dtype).reshape(a.shape) for i, (key, a) in enumerate(frozen.items())}
            for field in fields.values():
                field.flags.writeable = False
            updates = {}
            errors = {}

            def response(key):
                """Evaluate one block against a fixed stage snapshot."""
                value = self.responses[key](self._inputs(fields=fields, key=key), previous[key], time, dt)
                return _numeric(
                    values=_magnitude(value, self.units.get(key)),
                    name=key,
                    allow_complex=np.iscomplexobj(fields[key]),
                )

            for stage in self.stages:
                targets = list(pool.map(response, stage)) if pool is not None and len(stage) > 1 else [response(key) for key in stage]
                for key, target in zip(stage, targets):
                    old = fields[key]
                    if old.shape != target.shape:
                        raise ValueError(f"Shape changed for {key}")
                    delta = target - old
                    errors[key] = float(np.max(abs(delta)) / (absolute[key] + relative[key] * max(np.max(abs(target)), np.max(abs(old)))))
                    updates[key] = delta.ravel().view(float)
                    if method == "segregated":
                        fields[key] = np.asarray(old + relaxation * delta)
                        fields[key].flags.writeable = False
            return np.concatenate([updates[key] for key in frozen]), errors

        iterates = []
        defects = []
        parallel = self.workers > 1 and any(len(stage) > 1 for stage in self.stages)
        with ThreadPoolExecutor(max_workers=self.workers) if parallel else nullcontext() as pool:
            for _ in range(iterations):
                # A successful line search already evaluated this state.
                if method != "newton_krylov" or not history:
                    residual, errors = evaluate(vector)
                history.append(errors)
                if max(errors.values()) <= 1:
                    result = {key: vector[offsets[i] : offsets[i + 1]].view(a.dtype).reshape(a.shape).copy() for i, (key, a) in enumerate(frozen.items())}
                    return CoupledState(result, time, tuple(history))
                if method == "newton_krylov":
                    # Scale input and residual together for each physics block.
                    # Include the target so zero initial fields can acquire scale.
                    scale = np.empty_like(vector)
                    for key, start, end in zip(frozen, offsets[:-1], offsets[1:]):
                        scale[start:end] = max(absolute[key] / relative[key], np.max(abs(vector[start:end])), np.max(abs(residual[start:end])))
                    scaled = residual / scale
                    beta = np.linalg.norm(scaled)
                    if not np.isfinite(beta) or not beta:
                        raise ConvergenceError("Nonfinite or unresolved coupled defect")
                    # Solve -D^-1 J D y = D^-1 F using reorthogonalized Arnoldi.
                    # Rebuild at every nonlinear step instead of storing an N² matrix.
                    depth = min(24, vector.size)
                    basis = np.empty((depth + 1, vector.size))
                    basis[0] = scaled / beta
                    h = np.zeros((depth + 1, depth))
                    rhs = np.zeros(depth + 1)
                    rhs[0] = beta
                    for j in range(depth):
                        epsilon = np.cbrt(np.finfo(float).eps) / np.max(abs(basis[j]))
                        step = epsilon * scale * basis[j]
                        w = (evaluate(vector - step)[0] - evaluate(vector + step)[0]) / (2 * epsilon * scale)
                        q = basis[: j + 1]
                        for _pass in range(2):
                            coefficients = q @ w
                            h[: j + 1, j] += coefficients
                            w -= coefficients @ q
                        h[j + 1, j] = np.linalg.norm(w)
                        small = h[: j + 2, : j + 1]
                        y = np.linalg.lstsq(small, rhs[: j + 2], rcond=1e-12)[0]
                        if np.linalg.norm(small @ y - rhs[: j + 2]) <= 0.01 * beta or h[j + 1, j] < 1e-13:
                            break
                        basis[j + 1] = w / h[j + 1, j]
                    correction = scale * (y @ q)
                    del basis, q
                    damping = relaxation
                    for _trial in range(12):
                        candidate = vector + damping * correction
                        defect, candidate_errors = evaluate(candidate)
                        if np.linalg.norm(defect / scale) < (1 - 1e-4 * damping) * beta:
                            vector = candidate
                            residual, errors = defect, candidate_errors
                            break
                        damping *= 0.5
                    else:
                        raise ConvergenceError(f"Newton-Krylov stalled: {errors}")
                    continue
                if method == "newton":
                    jacobian = np.empty((len(vector), len(vector)))
                    for column, value in enumerate(vector):
                        step = np.sqrt(np.finfo(float).eps) * max(1, abs(value))
                        perturbed = vector.copy()
                        perturbed[column] += step
                        jacobian[:, column] = (evaluate(perturbed)[0] - residual) / step
                    try:
                        residual = np.linalg.solve(jacobian, -residual)
                    except np.linalg.LinAlgError as error:
                        raise RuntimeError("Singular coupled Jacobian") from error
                if method == "anderson":
                    iterates.append(vector.copy())
                    defects.append(residual)
                    if len(defects) > 6:
                        iterates.pop(0)
                        defects.pop(0)
                    if len(defects) > 1:
                        # Scale real and imaginary parts together within each block.
                        weights = np.empty_like(vector)
                        for key, start, end in zip(frozen, offsets[:-1], offsets[1:]):
                            weights[start:end] = 1 / (absolute[key] + relative[key] * np.max(abs(vector[start:end])))
                        differences = np.diff(defects, axis=0).T
                        factors = np.linalg.lstsq(weights[:, None] * differences, weights * residual, rcond=1e-10)[0]
                        proposal = vector + relaxation * residual - (np.diff(iterates, axis=0).T + relaxation * differences) @ factors
                        if np.isfinite(proposal).all() and np.linalg.norm(factors) < 1e4:
                            vector = proposal
                            continue
                        iterates.clear()
                        defects.clear()
                vector += relaxation * residual
        raise ConvergenceError(f"Coupling did not converge: {history[-1]}")

    def evolve(self, *, initial, duration, step, tolerance=1e-3, absolute=1e-8, max_steps=10000, **options):
        """Advance first-order implicit responses with step doubling.

        Parameters
        ----------
        initial : dict
            Fields at zero seconds.
        duration, step : float
            Final time and starting step in seconds.
        tolerance, absolute : float
            Relative and absolute temporal error targets across fields.
        max_steps : int
            Maximum number of attempted steps including rejections.
        **options
            Nonlinear solve controls passed to solve.

        Returns
        -------
        tuple of CoupledState
            Accepted endpoints excluding the initial condition.
        """
        if not (0 < duration < np.inf and 0 < step < np.inf and 0 < tolerance < 1 and 0 < absolute < np.inf):
            raise ValueError("Invalid time controls")
        states = []
        time = 0.0
        for _ in range(max_steps):
            h = min(step, duration - time)
            if time + h / 2 <= time:
                raise RuntimeError("Time step underflow")
            try:
                full = self.solve(initial=initial, time=time + h, dt=h, **options)
                half = self.solve(initial=initial, time=time + h / 2, dt=h / 2, **options)
                fine = self.solve(initial=half.fields, time=time + h, dt=h / 2, **options)
            except RuntimeError:
                step = h / 2
                continue
            error = max(float(np.max(abs(value - full.fields[k]) / (absolute + tolerance * np.maximum(abs(value), abs(full.fields[k]))))) for k, value in fine.fields.items())
            if error <= 1:
                states.append(fine)
                initial = fine.fields
                time += h
                if time >= duration:
                    return tuple(states)
            step = h * np.clip(0.9 / np.sqrt(max(error, 1e-12)), 0.2, 2)
        raise RuntimeError("Adaptive integration exceeded the step budget")
