"""Common optical mesh planning and scalar finite-box convergence studies."""

from dataclasses import dataclass
from math import ceil, isfinite, pi, sqrt
from numbers import Integral, Real

import numpy as np

from .coupling import FieldTransfer
from .geometries import MultilayerWaveguide, RibWaveguide
from .layer_mesh import layer_mesh
from .materials import AnisotropicMaterial
from .solvers import solve_modes
from .waveguide import Waveguide, WaveguideMesh


@dataclass(frozen=True)
class OpticalScale:
    """Maximum axis intervals in metres for one material and wavelength."""

    material: str
    wavelength: float
    index: complex
    phase: float | None
    attenuation: float | None
    evanescent: float | None


@dataclass(frozen=True)
class OpticalPlan:
    """One common mesh for all sampled vacuum wavelengths."""

    wavelengths: tuple[float, ...]
    scales: tuple[OpticalScale, ...]
    geometry: tuple[float, float]
    maximum_step: tuple[float, float]
    shape: tuple[int, int]

    @property
    def triangles(self):
        return 2 * self.shape[0] * self.shape[1]

    @property
    def nodes(self):
        return (self.shape[0] + 1) * (self.shape[1] + 1)


def _positive(*counts):
    if any(isinstance(i, bool) or not isinstance(i, Integral) or i < 1 for i in counts):
        raise ValueError("Use positive integer sampling counts and budgets.")


def _spans(guide):
    # Mirror layer_mesh anchors, including the two continuous-film
    # conventions. Distinct planes correspond to separate geometry spans.
    half = np.asarray(guide.size) / 2
    bounds = [-half, half]
    for name, (_, corners, _) in guide._regions.items():
        if len(corners) != 2:
            raise ValueError(f"{name} requires a rectangular region for layer meshing.")
        low, high = np.clip(corners, -half, half)
        if isinstance(guide, MultilayerWaveguide) and name.startswith("layer_") and low[0] == high[0] == 0:
            low[0], high[0] = -half[0], half[0]
        if isinstance(guide, RibWaveguide):
            if name == "slab":
                low[0], high[0] = -half[0], half[0]
            if name == "rib":
                low[1] = np.clip(guide._regions["slab"][1][-1][1], -half[1], half[1])
        if not np.all(high > low):
            raise ValueError(f"{name} has no resolved area inside the guide.")
        bounds.extend((low, high))
    return tuple(np.diff(np.unique(axis)) for axis in np.asarray(bounds).T)


def plan_optical_mesh(*, guide, wavelengths, phase_samples=8, decay_samples=3, feature_intervals=2) -> OpticalPlan:
    """Recommend a common rectangular grid without allocating its triangles.

    Vacuum wavelengths and all reported steps are in metres. For passive
    scalar materials sample local phase cycles and amplitude e-folds.
    Use the highest real index as an upper estimate of the modal index
    for dielectric evanescent decay. Resolve each projected geometric span.
    """
    if not isinstance(guide, Waveguide):
        raise TypeError("Provide a Waveguide.")
    _positive(phase_samples, decay_samples, feature_intervals)
    waves = np.asarray(wavelengths)
    if waves.ndim != 1 or not waves.size or waves.dtype.kind not in "iuf" or not np.all(np.isfinite(waves) & (waves > 0)):
        raise ValueError("Supply a nonempty vector of positive finite wavelengths in metres.")
    waves = tuple(map(float, waves))
    spans = _spans(guide)
    materials = {"background": guide.background, **{name: region[0] for name, region in guide._regions.items()}}
    if any(isinstance(getattr(model, "optical", model), AnisotropicMaterial) for model in materials.values()):
        raise ValueError("Optical sizing requires scalar materials.")
    scales = []
    optical = float("inf")
    for wavelength in waves:
        indices = {name: complex(model(wavelength=wavelength)) for name, model in materials.items()}
        if any(not isfinite(abs(n)) or n.real < 0 or n.imag < 0 or n == 0 for n in indices.values()):
            raise ValueError("Expected finite nonzero passive indices with nonnegative real and imaginary parts.")
        highest = max(n.real for n in indices.values())
        for name, n in indices.items():
            phase = wavelength / (n.real * phase_samples) if n.real else None
            attenuation = wavelength / (2 * pi * n.imag * decay_samples) if n.imag else None
            evanescent = None
            if not n.imag and n.real < highest:
                evanescent = wavelength / (2 * pi * sqrt((highest - n.real) * (highest + n.real)) * decay_samples)
            limits = [v for v in (phase, attenuation, evanescent) if v is not None]
            if not all(isfinite(v) and v > 0 for v in limits):
                raise ValueError("Optical length outside floating point range.")
            optical = min(optical, *limits)
            scales.append(OpticalScale(name, wavelength, n, phase, attenuation, evanescent))

    geometry = tuple(float(min(axis) / feature_intervals) for axis in spans)
    steps = tuple(min(h, optical) for h in geometry)
    shape = []
    for axis, length, step in zip(spans, guide.size, steps, strict=True):
        if step <= 32 * np.finfo(float).eps * length:
            raise ValueError("Required optical or geometric spacing is below layer mesh precision.")
        # layer_mesh allocates at least floor(N * span / length) intervals
        # when each ideal count is >= 1. Reserve one extra count for roundoff.
        needed = max(ceil(ceil(float(span / step)) * float(length / span)) for span in axis)
        shape.append(max(3, needed + 1))
    return OpticalPlan(waves, tuple(scales), geometry, steps, tuple(shape))


@dataclass(frozen=True)
class OpticalLevel:
    shape: tuple[int, int]
    triangles: int
    nodes: int
    indices: tuple[float, ...]
    changes: tuple[float, ...]
    overlaps: tuple[float, ...]
    gaps: tuple[float, ...]
    consecutive_passes: int


@dataclass(frozen=True)
class OpticalSweep:
    """Completed levels and the last computed fundamental fields by column."""

    plan: OpticalPlan
    status: str
    message: str
    history: tuple[OpticalLevel, ...]
    section: WaveguideMesh | None
    fields: np.ndarray | None

    @property
    def converged(self):
        return self.status == "converged"


def solve_optical_sweep(*, guide, wavelengths, atol, rtol=0.0, phase_samples=8, decay_samples=3, feature_intervals=2, max_triangles=100000, max_iterations=4, consecutive=2, minimum_overlap=0.99, minimum_gap=1e-8) -> OpticalSweep:
    """Refine the linear finite-box scalar fundamental on a shared grid.

    Require successive effective-index changes <= atol + rtol * index
    at every sampled wavelength. Verify cross-mesh overlap and separation
    from the second mode. No convergence claim for open-domain truncation.
    """
    _positive(max_triangles, max_iterations, consecutive)
    if any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) or v < 0 for v in (atol, rtol, minimum_overlap, minimum_gap)) or not (atol or rtol) or not 0 < minimum_overlap <= 1 or minimum_gap <= 0:
        raise ValueError("Check index tolerances, positive mode gap and overlap in (0,1].")
    plan = plan_optical_mesh(guide=guide, wavelengths=wavelengths, phase_samples=phase_samples, decay_samples=decay_samples, feature_intervals=feature_intervals)
    if any(sample.index.imag for sample in plan.scales):
        raise ValueError("Lossy indices support sizing only. The scalar mode solver requires real indices.")
    # Freeze dispersion at the planning samples across all refinement levels.
    indices = np.array([s.index.real for s in plan.scales]).reshape(len(plan.wavelengths), -1)
    if any(not isfinite(float(atol) + float(rtol) * n) or atol + rtol * n <= 64 * np.finfo(float).eps * n for n in indices.max(axis=1)):
        raise ValueError("Choose finite index tolerances above binary64 roundoff.")
    history = []
    section = fields = None

    def finish(status, message):
        return OpticalSweep(plan, status, message, tuple(history), section, fields)

    nx, ny = plan.shape
    passes = 0
    for _ in range(max_iterations):
        if 2 * nx * ny > max_triangles or (nx + 1) * (ny + 1) > np.iinfo(np.int32).max:
            return finish("budget_reached", f"The next common mesh needs {2 * nx * ny} triangles and {(nx + 1) * (ny + 1)} nodes.")
        try:
            current = layer_mesh(guide=guide, shape=(nx, ny), growth=1, max_triangles=max_triangles)
            space = current.space
            for axis, maximum in enumerate(plan.maximum_step):
                if np.diff(np.unique(space.points[:, axis])).max() > maximum + 32 * np.finfo(float).eps * guide.size[axis]:
                    raise ValueError("Generated grid exceeded the planned spacing.")
        except (ValueError, RuntimeError, ArithmeticError) as error:
            return finish("mesh_failed", str(error))
        values, modes, changes, overlaps, gaps = [], [], [], [], []
        ambiguous = False
        try:
            if section is not None:
                previous = FieldTransfer(source=section.space, target=space).apply(values=fields)
                mass = space.mass()
            for j, wavelength in enumerate(plan.wavelengths):
                effective, pair = solve_modes(space=space, wavelength=wavelength, refractive_index=indices[j, current.labels], count=2)
                if not np.all(np.isfinite(effective)) or not np.all(np.isfinite(pair)):
                    raise ValueError("Nonfinite scalar mode.")
                values.append(float(effective[0]))
                gaps.append(float(effective[0] - effective[1]))
                mode = pair[:, 0]
                if section is not None:
                    weighted = mass @ previous[:, j]
                    overlap = (pair.T @ weighted) / sqrt(previous[:, j] @ weighted)
                    if not np.all(np.isfinite(overlap)) or np.any(abs(overlap) > 1 + 1e-10):
                        raise ValueError("Invalid modal overlap.")
                    ambiguous |= abs(overlap[1]) >= abs(overlap[0])
                    overlaps.append(min(1.0, float(abs(overlap[0]))))
                    changes.append(abs(values[-1] - history[-1].indices[j]))
                    if overlap[0] < 0:
                        mode = -mode
                modes.append(mode)
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as error:
            return finish("solver_failed", str(error))

        section, fields = current, np.column_stack(modes)
        fields.flags.writeable = False
        unresolved = ambiguous or min(gaps) < minimum_gap or (overlaps and min(overlaps) < minimum_overlap)
        passed = changes and not unresolved and all(change <= atol + rtol * index for change, index in zip(changes, values))
        passes = passes + 1 if passed else 0
        history.append(OpticalLevel((nx, ny), len(space.cells), len(space.points), tuple(values), tuple(changes), tuple(overlaps), tuple(gaps), passes))
        if unresolved:
            return finish("mode_unresolved", "Fundamental mode is poorly separated or overlap is ambiguous. Review the modal subspace and initial grid.")
        if passes >= consecutive:
            return finish("converged", "All sampled wavelengths passed consecutive index and overlap checks.")
        nx, ny = 2 * nx, 2 * ny
    return finish("target_not_reached", "Solve limit reached before consecutive checks passed.")
