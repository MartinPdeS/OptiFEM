"""Step convergence for named, possibly complex physical observables."""

from collections.abc import Mapping
from dataclasses import dataclass
import numpy as np
from .core.arrays import _magnitude, _numeric, _real


@dataclass(frozen=True)
class ObservableSensitivity:
    """Derivatives indexed by parameter and then observable, in nominal units.

    change is the absolute difference between two step sizes. It is a
    diagnostic, not an error bound. scheme identifies the stencil per input.
    """

    nominal: dict
    derivatives: dict
    change: dict
    scheme: dict
    evaluations: int


def observable_sensitivity(*, evaluate, parameters, steps, bounds=None) -> ObservableSensitivity:
    """Differentiate named observables with respect to real scalar parameters.

    Pass a deterministic keyword callback returning a mapping of fixed-shape
    numeric scalars, arrays or Pint quantities. Steps and optional (low, high)
    bounds for each varied parameter use its nominal unit. Unit-bearing inputs
    require compatible unit-bearing perturbations. Use temperature differences
    for steps about an absolute temperature.

    Uses second-order centered differences or a second-order one-sided stencil
    near a bound. Returns the h/2 estimate alongside its change from h.
    Use tracked branches for modal derivatives and inspect both mesh and step
    dependence. One nominal solve is shared across parameters.
    """
    bounds = {} if bounds is None else bounds
    if not steps or not steps.keys() <= parameters.keys() or not bounds.keys() <= steps.keys():
        raise ValueError("Provide steps for known parameters and bounds only for varied ones")
    plans = {}
    for key, step in steps.items():
        x = parameters[key]
        unit = getattr(x, "units", None)
        delta_unit = (x - x).units if unit is not None else None

        def scalar(value, expected, key=key):
            if (expected is None) != (getattr(value, "units", None) is None):
                raise ValueError(f"Match the parameter units for {key}")
            data = _real(values=_magnitude(value, expected), name=key)
            if data.ndim:
                raise ValueError("Use scalar parameters and steps")
            return float(data)

        value = scalar(x, unit)
        h = scalar(step, delta_unit)
        lo, hi = -np.inf, np.inf
        if key in bounds:
            low, high = bounds[key]
            if low is not None:
                lo = scalar(low, unit)
            if high is not None:
                hi = scalar(high, unit)
        if not lo <= value <= hi or h <= 0 or value + h / 2 == value or value - h / 2 == value:
            raise ValueError(f"Check bounds and positive resolvable step for {key}")
        if value - h >= lo and value + h <= hi:
            offsets = (-1.0, -0.5, 0.5, 1.0)
            scheme = "centered"
        elif value + 2 * h <= hi:
            offsets = (0.5, 1.0, 2.0)
            scheme = "forward"
        elif value - 2 * h >= lo:
            offsets = (-0.5, -1.0, -2.0)
            scheme = "backward"
        else:
            raise ValueError(f"Reduce the step to fit the bounds for {key}")
        points = [value + k * h for k in offsets]
        if not np.isfinite(points).all() or len(set(points + [value])) != len(points) + 1:
            raise ValueError(f"Unresolvable perturbations for {key}")
        plans[key] = (h, scheme, dict(zip(offsets, points, strict=True)), delta_unit)

    nominal = {}

    def sample(inputs):
        result = evaluate(**inputs)
        if not isinstance(result, Mapping) or not result or (nominal and result.keys() != nominal.keys()):
            raise ValueError("Return the same nonempty mapping of observables at every evaluation")
        values = {}
        for name, value in result.items():
            reference = nominal.get(name, value)
            unit = getattr(reference, "units", None)
            if (unit is None) != (getattr(value, "units", None) is None):
                raise ValueError(f"Observable unit changed for {name}")
            data = _numeric(values=_magnitude(value, unit), name=name).copy()
            if nominal and data.shape != np.shape(reference):
                raise ValueError(f"Observable shape changed for {name}")
            if not data.size:
                raise ValueError("Empty observable")
            values[name] = data if unit is None else type(reference)(data, unit)
        return values

    nominal = sample(dict(parameters))
    derivatives, changes, schemes = {}, {}, {}
    evaluations = 1
    for key, (h, scheme, points, delta_unit) in plans.items():
        rows = {0.0: nominal}
        for offset, point in points.items():
            x = parameters[key]
            perturbed = point if delta_unit is None else type(x)(point, x.units)
            rows[offset] = sample({**parameters, key: perturbed})
            evaluations += 1
        derivatives[key], changes[key], schemes[key] = {}, {}, scheme
        for name, base in nominal.items():
            estimates = []
            for factor in (1.0, 0.5):
                if scheme == "centered":
                    diff = rows[factor][name] - rows[-factor][name]
                else:
                    direction = 1 if scheme == "forward" else -1
                    diff = direction * (4 * (rows[direction * factor][name] - base) - (rows[2 * direction * factor][name] - base))
                denominator = 2 * factor * h
                if delta_unit is not None:
                    denominator = denominator * delta_unit
                estimates.append(diff / denominator)
            change = abs(estimates[0] - estimates[1])
            if not all(np.isfinite(getattr(v, "magnitude", v)).all() for v in (*estimates, change)):
                raise ValueError("Nonfinite derivative or step change")
            derivatives[key][name] = estimates[1]
            changes[key][name] = change
    return ObservableSensitivity(nominal, derivatives, changes, schemes, evaluations)
