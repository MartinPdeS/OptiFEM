"""Tracked finite differences and empirical absorber selection."""

from collections.abc import Callable, Mapping
from copy import copy
from dataclasses import dataclass
import numpy as np
from .maxwell import VectorModes
from .forms import AffineElements
from .mixed import ConstrainedSystem
from .space import FunctionSpace
from .core.arrays import _real
from .tracking import track_modes
from .verification import VerificationResult, verify_modes


@dataclass(frozen=True, kw_only=True)
class SensitivityResult:
    """Centered derivatives for one real design variable.

    Attributes
    ----------
    effective_indices, loss_db_per_m, effective_area : ndarray, shape (M,)
        Derivatives per input unit of complex index, dB/m and m².
    index_change : ndarray, shape (M,)
        Absolute difference between index derivatives at steps h and h/2.
    confidence : ndarray, shape (M,)
        Lowest electric overlap confidence across four perturbed solutions.
    connectivity_changed : bool
        True if any perturbed mesh has different cell connectivity.
    """

    effective_indices: np.ndarray
    loss_db_per_m: np.ndarray
    effective_area: np.ndarray
    index_change: np.ndarray
    confidence: np.ndarray
    connectivity_changed: bool


def sensitivity(*, solve: Callable[..., VectorModes], parameters: Mapping[str, float], steps: Mapping[str, float], minimum_overlap: float = 0.9) -> dict[str, SensitivityResult]:
    """Differentiate tracked modes about a nominal design.

    Parameters
    ----------
    solve : callable
        Accepts design parameters as keywords and returns VectorModes.
    parameters : mapping
        Nominal real scalar inputs in SI units.
    steps : mapping
        Positive central difference steps for a subset of those inputs.
    minimum_overlap : float
        Reject weaker matches. Individual derivatives at degeneracies
        depend on the basis and may be undefined.

    Returns
    -------
    dict
        Half-step derivatives by parameter. Check mesh and step convergence.
    """
    if not steps or not steps.keys() <= parameters.keys():
        raise ValueError("Provide steps for known parameters")
    nominal = dict(parameters)
    reference = solve(**nominal)
    results = {}
    for key, step in steps.items():
        value, step = _real(values=[nominal[key], step], name="parameter and step")
        if np.ndim(step) or step <= 0 or value + step / 2 == value or value - step / 2 == value:
            raise ValueError("Expected a positive resolvable scalar step")
        confidence = np.ones_like(reference.residuals)
        differences = []
        changed = False
        for delta in (step, step / 2):
            pair = []
            for offset in (-delta, delta):
                candidate = solve(**(nominal | {key: value + offset}))
                changed |= not np.array_equal(candidate.space.cells, reference.space.cells)
                aligned = track_modes(results=[reference, candidate], minimum_overlap=minimum_overlap)[-1]
                confidence = np.minimum(confidence, aligned.tracking_confidence)
                pair.append(aligned)
            lower, upper = pair
            differences.append({name: (getattr(upper, name) - getattr(lower, name)) / (2 * delta) for name in ("effective_indices", "loss_db_per_m", "effective_area")})
        results[key] = SensitivityResult(connectivity_changed=changed, **differences[1], index_change=abs(differences[1]["effective_indices"] - differences[0]["effective_indices"]), confidence=confidence)
    return results


@dataclass(frozen=True, kw_only=True)
class PMLResult:
    """Selected widths in m, peak stretch and verification on the enlarged box.

    The best sampled configuration can fail. Inspect verification.converged
    before reporting loss. Scores above one exceed a requested tolerance.
    """

    thickness: tuple[float, float]
    strength: float
    verification: VerificationResult
    scores: tuple[tuple[tuple[float, float], float, float], ...]


def optimize_pml(*, guide, wavelength: float, target_index: complex, thicknesses=None, strengths=(1.0, 2.0, 4.0), index_tolerance: float = 1e-5, loss_tolerance: float = 1e-3, minimum_overlap: float = 0.9, resolutions=None, **options) -> PMLResult:
    """Search absorber widths and strengths around a fixed physical box.

    Parameters
    ----------
    guide : Waveguide
        Rectangular physical domain without absorbing layers.
    wavelength : float
        Vacuum wavelength in meters.
    target_index : complex
        Common mode search shift.
    thicknesses : iterable, optional
        Candidate scalar or xy widths in meters. Zero disables
        one axis. Defaults to half and one vacuum wavelength.
    strengths : iterable
        Positive peak imaginary stretches. Provide at least two distinct
        width and strength combinations.
    index_tolerance, loss_tolerance : float
        Positive absolute stability limits for complex index and dB/m.
    minimum_overlap : float
        Branch confidence required between configurations.
    resolutions : sequence of int, optional
        At least three increasing mesh levels for the physical box.
    **options
        Vector solver settings such as order, count and symmetry.

    Returns
    -------
    PMLResult
        Minimum worst normalized change across mesh, domain, width and
        strength perturbations. Stability alone cannot certify radiation loss.
    """
    if guide.radial_mesh or "pml_thickness" in options or "pml_strength" in options:
        raise ValueError("Use a rectangular physical box and the candidate lists")
    index_tolerance, loss_tolerance, minimum_overlap, wavelength = _real(values=[index_tolerance, loss_tolerance, minimum_overlap, wavelength], name="search controls")
    if min(index_tolerance, loss_tolerance, wavelength) <= 0 or not 0 <= minimum_overlap <= 1:
        raise ValueError("Invalid PML search tolerances")
    widths = []
    for item in (wavelength / 2, wavelength) if thicknesses is None else thicknesses:
        width = np.broadcast_to(_real(values=item, name="thickness"), (2,))
        if np.any(width < 0) or not np.any(width):
            raise ValueError("Invalid candidate width")
        widths.append(tuple(width))
    peaks = _real(values=tuple(strengths), name="strengths")
    if not widths or peaks.ndim != 1 or not peaks.size or np.any(peaks <= 0) or len(set(widths)) * len(set(peaks)) < 2:
        raise ValueError("Provide at least two distinct positive PML configurations")
    levels = tuple(resolutions) if resolutions is not None else (guide.resolution, int(np.ceil(1.5 * guide.resolution)), 2 * guide.resolution)
    if any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 2 for n in levels):
        raise ValueError("Expected positive integer mesh levels")
    scores = []
    best = None
    reference = None
    for thickness in widths:
        variant = copy(guide)
        variant.size = tuple(np.array(guide.size) + 2 * np.array(thickness))
        scaled = [int(np.ceil(n * max(variant.size) / max(guide.size) - 1e-12)) for n in levels]
        for strength in peaks:
            try:
                result = verify_modes(guide=variant, wavelength=wavelength, target_index=target_index, resolutions=scaled, index_tolerance=index_tolerance, loss_tolerance=loss_tolerance, minimum_overlap=minimum_overlap, pml_thickness=thickness, pml_strength=strength, **options)
            except RuntimeError:
                scores.append((thickness, float(strength), np.inf))
                continue
            if reference is None:
                reference = result.modes
            confidence = track_modes(results=[reference, result.modes])[-1].tracking_confidence.min()
            if confidence < minimum_overlap:
                scores.append((thickness, float(strength), np.inf))
                continue
            # Match the verification decision. Earlier exploratory grids
            # must not penalize a stable candidate more than a failed one.
            required = [check for check in result.checks if check.name.startswith("mesh ")][-2:]
            required.extend(check for check in result.checks if not check.name.startswith("mesh "))
            score = max(max(check.index_change / index_tolerance, check.loss_change / loss_tolerance) for check in required)
            if options.get("relative_loss_tolerance") is not None:
                score = max(score, max(check.relative_loss_change / options["relative_loss_tolerance"] for check in required))
            if options.get("splitting_tolerance") is not None:
                score = max(score, max(check.splitting_change / options["splitting_tolerance"] for check in required))
            if not result.converged:
                score = max(score, np.nextafter(1.0, 2.0))
            scores.append((thickness, float(strength), score))
            if best is None or score < best[0]:
                best = (score, thickness, float(strength), result)
    if best is None:
        raise RuntimeError("No PML candidate produced a converged eigenpair")
    return PMLResult(thickness=best[1], strength=best[2], verification=best[3], scores=tuple(scores))


@dataclass(frozen=True, kw_only=True)
class ThermalDesign:
    """Cell fractions, nodal rise in K, cell objective gradient and compliance history in W K."""

    density: np.ndarray
    temperature: np.ndarray
    gradient: np.ndarray
    history: np.ndarray


def thermal_topology(*, space: FunctionSpace, load, sink: str, conductivity: tuple[float, float], fraction: float, initial=None, iterations: int = 20, penalty: float = 3.0, progress=None) -> ThermalDesign:
    """Minimize thermal compliance at fixed conductive volume by projected descent.

    Parameters
    ----------
    space : FunctionSpace
        Linear triangles (unit depth) or tetrahedra in metres.
    load : array_like
        Fixed assembled nodal heat loads (W). For planar models use W/m.
    sink : str
        Plane held at zero temperature rise. Other boundaries are insulated.
    conductivity : tuple
        Increasing positive background and solid conductivities (W/m/K).
    fraction : float
        Prescribed volume-weighted mean density strictly between zero and one.
    initial : array_like, optional
        Feasible cell densities, uniform by default.
    iterations : int
        Maximum accepted updates. Zero evaluates the design and derivative only.
    penalty : float
        Density interpolation exponent, at least one.
    progress : callable, optional
        Receives each accepted ThermalDesign, including the initial point.

    Returns
    -------
    ThermalDesign
        Best accepted density and self-adjoint sensitivity. This unfiltered
        relaxation has no minimum feature size and may be mesh dependent.
    """
    volumes = space.measures
    lower, upper = conductivity
    if not np.all(np.isfinite([lower, upper, fraction, penalty])) or not 0 < lower < upper or not 0 < fraction < 1 or penalty < 1:
        raise ValueError("Check conductivities, volume fraction and penalty")
    if type(iterations) is not int or iterations < 0:
        raise ValueError("Expected nonnegative iteration count")
    source = _real(values=load, name="load")
    if source.shape != (len(space.points),):
        raise ValueError("Expected one fixed load per node")
    fixed = np.unique(space.boundary_facets[space.face_indices(name=sink)])
    if not len(fixed):
        raise ValueError("Sink has no boundary facets")
    basis = AffineElements(space=space)
    weights = volumes / volumes.sum()
    design = np.full(len(volumes), fraction) if initial is None else _real(values=initial, name="initial").copy()
    if design.shape != volumes.shape or np.any((design < 0) | (design > 1)) or abs(weights @ design - fraction) > 1e-10:
        raise ValueError("Initial density must satisfy bounds and volume fraction")
    history = []
    step = 0.2
    trial = design
    while True:
        coefficient = lower + (upper - lower) * trial**penalty
        solution = ConstrainedSystem(matrix=space.stiffness(coefficient=coefficient), dofs=fixed).solve(rhs=source)
        objective = float(source @ solution.values)
        if history and objective >= history[-1]:
            step *= 0.5
            if step < 1e-7:
                break
        else:
            design = trial
            history.append(objective)
            # K is symmetric and the objective uses the same load as the state.
            # The adjoint therefore equals the computed temperature.
            gradients = basis.gradient(values=solution.values)
            gradient = -volumes * penalty * (upper - lower) * design ** (penalty - 1) * np.sum(gradients**2, axis=1)
            result = ThermalDesign(density=design.copy(), temperature=solution.values, gradient=gradient.copy(), history=np.asarray(history))
            if progress is not None:
                progress(result)
            if len(history) > iterations or not np.any(gradient):
                break
            direction = -gradient / weights
            direction /= direction.max()
            step = min(0.2, step * 1.25)
        # One scalar Lagrange multiplier imposes volume after box projection.
        shifted = design + step * direction
        left, right = shifted.min() - 1, shifted.max()
        for _ in range(50):
            midpoint = (left + right) / 2
            trial = np.clip(shifted - midpoint, 0, 1)
            if weights @ trial > fraction:
                left = midpoint
            else:
                right = midpoint
        if np.max(abs(trial - design)) < 1e-9:
            break
    return result
