"""Empirical cross-section verification with independent mesh and boundary checks."""

from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING
import numpy as np
from .core.arrays import _magnitude, _real
from .tracking import track_modes
from .fullwave import sweep_maxwell_3d
from .meshes import box_mesh

if TYPE_CHECKING:
    from .maxwell import VectorModes


@dataclass(frozen=True)
class VerificationCheck:
    """Maximum differences across tracked branches for one perturbation.

    Index and residual are dimensionless. Loss changes are absolute dB/m.
    """

    name: str
    triangles: int
    index_change: float
    loss_change: float
    residual: float
    confidence: float
    passed: bool
    splitting_change: float | None = None
    relative_loss_change: float | None = None


@dataclass(frozen=True)
class VerificationResult:
    """Finest baseline solution and individual numerical checks, without error certification."""

    modes: "VectorModes"
    checks: tuple[VerificationCheck, ...]
    converged: bool

    def report(self) -> str:
        """Return a text report of observed changes and the combined decision."""
        lines = ["Check                  Cells    |Δn|       |Δloss| dB/m   Residual   Overlap  Result"]
        for item in self.checks:
            lines.append(f"{item.name:<21} {item.triangles:6d}   {item.index_change:9.2e}  {item.loss_change:12.3e}   {item.residual:8.1e}  {item.confidence:7.4f}  {'PASS' if item.passed else 'FAIL'}")
            if item.relative_loss_change is not None:
                lines.append(f"  Relative loss change {item.relative_loss_change:.3%}")
            if item.splitting_change is not None:
                lines.append(f"  Absolute change in mode splitting {item.splitting_change:.3e}")
        lines.append("Tolerance met" if self.converged else "Convergence not established")
        return "\n".join(lines)


def verify_modes(
    *,
    guide,
    wavelength: float,
    target_index: complex,
    resolutions=None,
    index_tolerance: float = 1e-5,
    loss_tolerance: float | None = None,
    splitting_tolerance: float | None = None,
    relative_loss_tolerance: float | None = None,
    minimum_overlap: float = 0.9,
    domain_factor: float | None = 1.25,
    check_order: bool = False,
    stop_when_stable: bool = False,
    **options,
) -> VerificationResult:
    """Refine a guide and independently perturb its boundaries.

    Parameters
    ----------
    guide : Waveguide
        Geometry centered on the bend reference, if applicable.
    wavelength : float
        Vacuum wavelength in meters.
    target_index : complex
        Shift used at every refinement.
    resolutions : sequence of int, optional
        At least three increasing levels. Defaults to the guide resolution,
        1.5 times that value and twice that value.
    index_tolerance : float
        Maximum absolute complex effective index change.
    loss_tolerance : float, optional
        Additional maximum absolute attenuation change in dB/m.
    relative_loss_tolerance : float, optional
        Maximum fractional loss change per branch relative to the larger
        magnitude. Two zero losses cannot establish a relative accuracy.
    splitting_tolerance : float, optional
        Absolute change allowed in the real index gap of two modes.
        Applies also to order, domain and absorber perturbations.
    minimum_overlap : float
        Required branch or subspace confidence.
    domain_factor : float or None
        Enlarge the domain at similar spacing. Use None for physical metal walls.
    check_order : bool
        Also compare against a neighboring polynomial order on the final mesh.
    stop_when_stable : bool
        Stop the mesh sequence after two consecutive successful changes.
        Domain, absorber and order checks still run at the accepted level.
    **options
        Vector solve controls, including count, bend radius, order and PML.

    Returns
    -------
    VerificationResult
        Two consecutive mesh comparisons and every enabled boundary and order
        check must pass. These are sensitivity tests, not certified error bounds.
    """
    wavelength = _magnitude(wavelength, "m")
    target_index = _magnitude(target_index, "dimensionless")
    levels = tuple(resolutions) if resolutions is not None else (guide.resolution, int(np.ceil(1.5 * guide.resolution)), 2 * guide.resolution)
    if len(levels) < 3 or any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 2 for n in levels) or np.any(np.diff(levels) <= 0):
        raise ValueError("Provide at least three increasing integer resolutions")
    limits = _real(values=[index_tolerance, minimum_overlap, loss_tolerance if loss_tolerance is not None else 0, domain_factor if domain_factor is not None else 2], name="verification controls")
    if limits[0] <= 0 or not 0 <= limits[1] <= 1 or limits[2] < 0 or limits[3] <= 1:
        raise ValueError("Invalid verification tolerances or domain expansion")
    if relative_loss_tolerance is not None and not 0 < relative_loss_tolerance < 1:
        raise ValueError("Choose a relative loss tolerance between zero and one.")
    if splitting_tolerance is not None:
        if options.get("count", 1) != 2 or not 0 < splitting_tolerance < np.inf:
            raise ValueError("Splitting convergence requires count=2 and a positive finite tolerance.")
    settings = dict(wavelength=wavelength, target_index=target_index, **options)
    checks = []

    def compare(*, reference, candidate, name, refinement=False):
        """Align modes and record the worst change across the requested group."""
        aligned = track_modes(results=[reference, candidate])[-1]
        delta = float(np.max(abs(aligned.effective_indices - reference.effective_indices)))
        loss = float(np.max(abs(aligned.loss_db_per_m - reference.loss_db_per_m)))
        confidence = float(aligned.tracking_confidence.min())
        residual = float(max(aligned.residuals.max(), reference.residuals.max()))
        passed = delta <= index_tolerance and confidence >= minimum_overlap and residual <= settings.get("rtol", 1e-8) and (loss_tolerance is None or loss <= loss_tolerance)
        relative_loss = None
        if relative_loss_tolerance is not None:
            magnitude = np.maximum(abs(aligned.loss_db_per_m), abs(reference.loss_db_per_m))
            difference = abs(aligned.loss_db_per_m - reference.loss_db_per_m)
            relative_loss = float(np.max(np.divide(difference, magnitude, out=np.full_like(difference, np.inf), where=magnitude > 0)))
            passed = passed and relative_loss <= relative_loss_tolerance
        gap = abs(aligned.birefringence - reference.birefringence) if len(aligned.effective_indices) == 2 else None
        if splitting_tolerance is not None:
            passed = passed and gap <= splitting_tolerance
        # Geometry anchors can yield exactly the same mesh at different levels.
        if refinement and np.array_equal(reference.space.points, candidate.space.points) and np.array_equal(reference.space.cells, candidate.space.cells):
            passed = False
            name += " (unchanged)"
        checks.append(VerificationCheck(name, len(candidate.space.cells), delta, loss, residual, confidence, bool(passed), gap, relative_loss))
        return aligned

    finest = guide.solve(resolution=levels[0], **settings)
    for level in levels[1:]:
        candidate = guide.solve(resolution=level, **settings)
        finest = compare(reference=finest, candidate=candidate, name=f"mesh {level}", refinement=True)
        if stop_when_stable and len(checks) >= 2 and all(item.passed for item in checks[-2:]):
            break
    mesh_checks = len(checks)
    required = checks[-2:]
    if check_order:
        degree = 1 if options.get("order", 1) == 2 else 2
        compare(reference=finest, candidate=guide.solve(resolution=level, **(settings | {"order": degree})), name=f"order {degree}")
    size = np.array(guide.size)
    perturbations = []
    thickness = np.broadcast_to(np.asarray(options.get("pml_thickness", 0)), (2,))
    if domain_factor is not None:
        # Keep conducting walls fixed when only one axis is open.
        expand = thickness > 0 if np.any(thickness) else np.ones(2, dtype=bool)
        perturbations.append(("domain", np.where(expand, size * domain_factor, size), settings))
    if np.any(thickness):
        # Grow the domain with the strip so that the physical buffer stays fixed.
        perturbations.append(("PML width", size + thickness, settings | {"pml_thickness": 1.5 * thickness}))
        perturbations.append(("PML strength", size, settings | {"pml_strength": 1.5 * options.get("pml_strength", 2)}))
    for label, lengths, parameters in perturbations:
        variant = copy(guide)
        variant.size = tuple(lengths)
        resolution = level if guide.radial_mesh else int(np.ceil(level * lengths.max() / size.max() - 1e-12))
        compare(reference=finest, candidate=variant.solve(resolution=resolution, **parameters), name=label)
    required.extend(checks[mesh_checks:])
    return VerificationResult(finest, tuple(checks), all(check.passed for check in required))


def verify_ports(*, size, wavelengths, shapes, material=None, tolerance=0.01, **options) -> dict[str, object]:
    """Refine a rectangular TEM fixture until both complex amplitudes stabilize.

    Parameters
    ----------
    size : array_like, shape (3,)
        Fixed dimensions in metres.
    wavelengths : array_like
        Vacuum wavelengths in metres, identical at every level.
    shapes : iterable of triples
        Increasing node counts along each axis. At least three grids.
    material : callable, optional
        Called once per grid with its mesh. Return permittivity as for
        sweep_maxwell_3d, optionally a function of wavelength in metres.
    tolerance : float
        Maximum absolute change of either dimensionless amplitude at any
        wavelength. Two consecutive changes must satisfy this criterion.
    **options : dict
        Solver and port options passed to a port-only sweep.

    Returns
    -------
    dict
        Final port results, level history, warnings and passed flag.
        A small empirical change cannot prove continuum accuracy.
    """
    size = _magnitude(size, "m")
    wavelengths = _magnitude(wavelengths, "m")
    grids = np.asarray(list(shapes))
    if grids.ndim != 2 or grids.shape[1] != 3 or len(grids) < 3 or grids.dtype.kind not in "iu" or np.any(grids < 2) or np.any(grids[1:] <= grids[:-1]):
        raise ValueError("Provide at least three grids increasing along all axes.")
    if not 0 < tolerance < 1:
        raise ValueError("Choose an amplitude tolerance between zero and one.")
    if {"geometry", "field_directory", "ports_only", "permittivity"} & options.keys():
        raise ValueError("Use a material callback and independent port-only grids.")
    consecutive = 0
    history = []
    previous = None
    for shape in grids:
        mesh = box_mesh(size=size, shape=tuple(map(int, shape)))
        results = sweep_maxwell_3d(mesh=mesh, wavelengths=wavelengths, ports_only=True, permittivity=1 if material is None else material(mesh), **options)
        current = np.array([(r.s11, r.s21) for r in results])
        change = None if previous is None else float(np.max(np.abs(current - previous)))
        warnings = tuple(dict.fromkeys(w for r in results for w in r.warnings))
        history.append(dict(shape=shape.tolist(), cells=len(mesh.cells), change=change, residual=max(r.residual for r in results), warnings=warnings))
        consecutive = consecutive + 1 if change is not None and change <= tolerance else 0
        if consecutive >= 2:
            break
        previous = current
        del mesh
    return dict(passed=consecutive >= 2 and not warnings, history=history, warnings=warnings, results=results)


def verify_scattering(*, wavelength, material, size, spacing, pml_depth, tolerance=0.03, absolute=0.0, max_cells=24000, levels=4, angular_order=8, hp=False, **options) -> dict[str, object]:
    """Refine a centered scattering box and test three independent perturbations.

    Parameters
    ----------
    wavelength : float
        Vacuum wavelength in metres.
    material : callable
        Called as material(points=centers) in metres with shape (N,3).
        Return passive relative permittivity per cell, including the host.
    size : array_like, shape (3,)
        Physical box lengths in metres, excluding absorbing layers.
    spacing, pml_depth : float
        Maximum initial cell spacing and layer thickness in metres.
    tolerance, absolute : float
        Relative threshold and absolute allowance in m² for each cross
        section. The relative threshold also limits the energy defect.
    max_cells, levels, angular_order : int
        Per-solve tetrahedron cap, maximum mesh levels and polar order.
    hp : bool
        Start at first order. If the power balance exceeds tolerance,
        enrich scatterer edges and faces to second order on that grid
        and restart the mesh comparison with the enriched space.
    **options
        Additional solve_scattering_3d arguments, including direction and solver.

    Returns
    -------
    dict
        Last baseline result, history, reason and passed flag. Two successive
        changes must meet the target before testing angular quadrature,
        thicker layers and a larger physical domain. These are sensitivity
        tests, not certified error bounds. Geometry is sampled at cell centers.
    """
    wavelength = _magnitude(wavelength, "m")
    spacing = _magnitude(spacing, "m")
    size = _magnitude(size, "m")
    pml_depth = _magnitude(pml_depth, "m")
    absolute = _magnitude(absolute, "m**2")
    from .space import FunctionSpace
    from .scattering import solve_scattering_3d

    if hp and ("order" in options or "local_order" in options):
        raise ValueError("Choose automatic enrichment or a fixed order")
    lengths = _real(values=size, name="physical lengths")
    if lengths.shape != (3,) or np.any(lengths <= 0) or not callable(material):
        raise ValueError("Provide three positive lengths and a material callback")
    if not (0 < spacing < np.inf and 0 < pml_depth < np.inf and 0 < tolerance < 1 and 0 <= absolute < np.inf):
        raise ValueError("Check spacing, layer thickness and tolerances")
    if any(type(value) is not int or value < minimum for value, minimum in [(levels, 3), (max_cells, 6), (angular_order, 2)]):
        raise ValueError("Check mesh levels, cell budget and quadrature order")
    if pml_depth < 2 * min(spacing, max(lengths) / 2):
        raise ValueError("Use at least two PML intervals per axis")
    history = []
    previous = None
    baseline = None
    stable = 0
    reason = "level limit"
    intervals = np.maximum(2, np.ceil(lengths / spacing))
    for level in range(levels):
        if level:
            intervals = np.ceil(intervals * 1.25)
        if 6 * np.prod(intervals) > max_cells:
            reason = "cell limit"
            break
        step = lengths / intervals
        layers = np.maximum(2, np.ceil(pml_depth / step - 1e-12))
        check_boundaries = False
        for check in ("mesh", "quadrature", "PML", "domain"):
            if check != "mesh" and not check_boundaries:
                break
            extra = np.maximum(1, np.ceil(intervals / 8)) if check == "domain" else 0
            padding = layers + np.ceil(layers / 2) if check == "PML" else layers
            counts = intervals + 2 * (padding + extra)
            if 6 * np.prod(counts) > max_cells:
                reason = "cell limit"
                break
            if check != "quadrature":
                extent = step * counts
                box = box_mesh(size=extent, shape=tuple(int(n) + 1 for n in counts))
                mesh = FunctionSpace(points=box.points - extent / 2, cells=box.cells)
                del box
                epsilon = material(points=mesh.points[mesh.cells].mean(axis=1))
            depth = np.full(3, pml_depth) + (padding - layers) * step
            order = angular_order * (2 if check == "quadrature" else 1)
            while True:
                result = solve_scattering_3d(mesh=mesh, wavelength=wavelength, permittivity=epsilon, pml_depth=depth, angular_order=order, **options)
                values = np.array([result.scattering, result.absorption, result.extinction])
                if not np.all(np.isfinite(values)) or not np.isfinite(result.residual):
                    raise RuntimeError("Nonfinite scattering result")
                balance = abs(values[2] - values[0] - values[1])
                delta = None if previous is None else abs(values - previous)
                close = delta is not None and np.all(delta <= absolute + tolerance * abs(values))
                valid = bool(values[0] + values[1] > 0 and balance <= absolute + tolerance * abs(values[2]) and result.residual <= tolerance)
                history.append(
                    dict(
                        level=level,
                        element_order=options.get("order", 1),
                        check=check,
                        cells=len(mesh.cells),
                        spacing=step.tolist(),
                        depth=depth.tolist(),
                        angular_order=order,
                        areas=values.tolist(),
                        change=None if delta is None else delta.tolist(),
                        balance=float(balance),
                        residual=float(result.residual),
                        passed=bool(valid and close),
                    )
                )
                if not (hp and check == "mesh" and options.get("order", 1) == 1 and balance > absolute + tolerance * abs(values[2])):
                    break
                options.update(order=2, local_order=True)
                previous = None
                stable = 0
            if check == "mesh":
                baseline = result
                previous = values
                stable = stable + 1 if close else 0
                if stable >= 2 and valid:
                    check_boundaries = True
        if reason == "cell limit":
            break
        if check_boundaries and all(row["passed"] for row in history[-3:]):
            reason = "target met"
            break
    if baseline is None:
        raise ValueError("Initial scattering grid exceeds the cell limit")
    return dict(result=baseline, history=history, passed=reason == "target met", reason=reason)


def verify_network(*, scattering, lossless=False, tolerance=1e-3) -> dict[str, object]:
    """Screen a reciprocal power-normalized optical network for physical consistency.

    Parameters
    ----------
    scattering : array_like, shape (N,N)
        Complex matrix in consistently phased reciprocal channel bases.
    lossless : bool
        Require completeness and power conservation across all channels.
    tolerance : float
        Absolute tolerance on amplitude reciprocity and fractional power.

    Returns
    -------
    dict
        Maximum reciprocity defect, worst coherent excess power, maximum
        absolute power defect and pass status. Missing radiation channels
        can mimic loss. This test does not certify mesh convergence.
    """
    matrix = np.asarray(scattering, dtype=complex)
    if matrix.ndim != 2 or not len(matrix) or matrix.shape[0] != matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite nonempty square S matrix.")
    if type(lossless) is not bool or not np.isscalar(tolerance) or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Choose a finite nonnegative tolerance and Boolean lossless flag.")
    powers = np.linalg.svd(matrix, compute_uv=False) ** 2
    reciprocity = float(np.max(abs(matrix - matrix.T)))
    excess = max(0.0, float(powers[0] - 1))
    defect = float(np.max(abs(powers - 1)))
    passed = max(reciprocity, defect if lossless else excess) <= tolerance
    return dict(reciprocity=reciprocity, excess=excess, defect=defect, passed=bool(passed))


def refinement_estimate(*, spacings, values, order_tolerance=0.25) -> dict[str, object]:
    """Estimate a scalar continuum limit on a geometric family of grids.

    Parameters
    ----------
    spacings : array_like, shape (N,)
        At least four strictly decreasing positive spacings in metres.
        Use the same geometry, boundary conditions, approximation order,
        time step and uniform refinement ratio throughout.
    values : array_like, shape (N,)
        Real scalar estimates of the same physical observable, coarse
        to fine, in consistent units.
    order_tolerance : float
        Maximum absolute difference of successive observed orders for
        extrapolation. Compare the observed order with theory separately.

    Returns
    -------
    dict
        Observed orders, Richardson limit and absolute correction in
        observable units. Unstable or oscillating histories report a
        reason and no estimate. The correction is not a confidence bound.
        Do not use element counts as a proxy for spacing on adaptive grids.
    """
    steps = _real(values=spacings, name="spacings")
    samples = _real(values=values, name="values")
    if steps.ndim != 1 or len(steps) < 4 or samples.shape != steps.shape or np.any(steps <= 0) or np.any(np.diff(steps) >= 0):
        raise ValueError("Supply at least four decreasing positive spacings and matching samples.")
    if not np.isscalar(order_tolerance) or not np.isfinite(order_tolerance) or order_tolerance < 0:
        raise ValueError("Choose a finite nonnegative order tolerance.")
    ratios = steps[:-1] / steps[1:]
    if not np.isfinite(ratios).all() or ratios[0] < 1.1 or not np.allclose(ratios, ratios[0], rtol=1e-6, atol=0):
        raise ValueError("Use a common refinement ratio of at least 1.1.")
    differences = np.diff(samples)
    scale = np.maximum(abs(samples[:-1]), abs(samples[1:]))
    unavailable = dict(limit=None, correction=None, orders=[])
    if not np.isfinite(differences).all() or np.any(abs(differences) <= 32 * np.finfo(float).eps * scale):
        return dict(unavailable, reason="Unresolved changes")
    if np.any(np.signbit(differences) != np.signbit(differences[0])):
        return dict(unavailable, reason="Oscillating changes")
    orders = -np.diff(np.log(abs(differences))) / np.log(ratios[0])
    if np.any(orders <= 0) or np.max(abs(np.diff(orders))) > order_tolerance:
        return dict(unavailable, orders=orders.tolist(), reason="Unstable order")
    correction = differences[-1] / np.expm1(orders[-1] * np.log(ratios[-1]))
    limit = samples[-1] + correction
    if not np.isfinite([limit, correction]).all():
        return dict(unavailable, reason="Unresolved limit")
    return dict(limit=float(limit), correction=float(abs(correction)), orders=orders.tolist(), reason="Stable observed order")


def estimate_mode_errors(*, results, spacings, minimum_overlap=0.95, order_tolerance=0.25) -> dict[str, object]:
    """Estimate mesh corrections to real modal indices and pair splitting.

    Parameters
    ----------
    results : sequence of VectorModes
        At least four solutions of the same model at one wavelength,
        ordered coarse to fine. Use the same polynomial order and domain.
    spacings : array_like
        Physical mesh spacings in metres on uniformly scaled grids.
    minimum_overlap : float
        Minimum accepted field or degenerate subspace overlap.
    order_tolerance : float
        Allowed variation in the observed convergence order.

    Returns
    -------
    dict
        Dimensionless Richardson estimates for each real index and, for
        two modes, absolute real splitting. Unstable sequences include a
        reason instead of a correction. These exclude material, domain,
        and model errors and are not confidence bounds.
    """
    if len(results) < 4 or any(mode.wavelength != results[0].wavelength or len(mode.effective_indices) != len(results[0].effective_indices) for mode in results):
        raise ValueError("Use four or more refinements at a fixed wavelength and mode count.")
    if any(not mode.resolved_modes().all() for mode in results):
        raise ValueError("Check residuals and absorber localization before estimating mesh errors.")
    aligned = track_modes(results=results, minimum_overlap=minimum_overlap)
    indices = np.array([mode.effective_indices.real for mode in aligned])
    estimates = [refinement_estimate(spacings=spacings, values=values, order_tolerance=order_tolerance) for values in indices.T]
    splitting = None
    if indices.shape[1] == 2:
        splitting = refinement_estimate(spacings=spacings, values=abs(indices[:, 0] - indices[:, 1]), order_tolerance=order_tolerance)
    return dict(indices=estimates, splitting=splitting)
