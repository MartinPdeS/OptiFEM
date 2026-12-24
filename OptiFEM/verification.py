"""Empirical cross-section verification with independent mesh and boundary checks."""

from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING
import numpy as np
from .core.arrays import _real
from .tracking import track_modes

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
        lines.append("Tolerance met" if self.converged else "Convergence not established")
        return "\n".join(lines)


def verify_modes(*, guide, wavelength: float, target_index: complex, resolutions=None, index_tolerance: float = 1e-5, loss_tolerance: float | None = None, minimum_overlap: float = 0.9, domain_factor: float | None = 1.25, check_order: bool = False, **options) -> VerificationResult:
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
    minimum_overlap : float
        Required branch or subspace confidence.
    domain_factor : float or None
        Enlarge the domain at similar spacing. Use None for physical metal walls.
    check_order : bool
        Also compare both polynomial orders on the final mesh.
    **options
        Vector solve controls, including count, bend radius, order and PML.

    Returns
    -------
    VerificationResult
        Two consecutive mesh comparisons and every enabled boundary and order
        check must pass. These are sensitivity tests, not certified error bounds.
    """
    levels = tuple(resolutions) if resolutions is not None else (guide.resolution, int(np.ceil(1.5 * guide.resolution)), 2 * guide.resolution)
    if len(levels) < 3 or any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 2 for n in levels) or np.any(np.diff(levels) <= 0):
        raise ValueError("Provide at least three increasing integer resolutions")
    limits = _real(values=[index_tolerance, minimum_overlap, loss_tolerance if loss_tolerance is not None else 0, domain_factor if domain_factor is not None else 2], name="verification controls")
    if limits[0] <= 0 or not 0 <= limits[1] <= 1 or limits[2] < 0 or limits[3] <= 1:
        raise ValueError("Invalid verification tolerances or domain expansion")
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
        # Geometry anchors can yield exactly the same mesh at different levels.
        if refinement and np.array_equal(reference.space.points, candidate.space.points) and np.array_equal(reference.space.cells, candidate.space.cells):
            passed = False
            name += " (unchanged)"
        checks.append(VerificationCheck(name, len(candidate.space.cells), delta, loss, residual, confidence, bool(passed)))
        return aligned

    finest = guide.solve(resolution=levels[0], **settings)
    for level in levels[1:]:
        candidate = guide.solve(resolution=level, **settings)
        finest = compare(reference=finest, candidate=candidate, name=f"mesh {level}", refinement=True)
    required = checks[-2:]
    if check_order:
        degree = 3 - options.get("order", 1)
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
    required.extend(checks[len(levels) - 1 :])
    return VerificationResult(finest, tuple(checks), all(check.passed for check in required))
