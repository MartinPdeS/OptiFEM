"""Bidirectional eigenmode expansion on a common transverse mesh."""

from collections.abc import Iterable, Sequence
from itertools import chain
from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike
from .maxwell import VectorModes
from .core.arrays import _magnitude, _real


@dataclass(frozen=True, kw_only=True)
class EMEResult:
    """Scattering matrix of a finite stack, with left port modes first.

    Attributes
    ----------
    scattering : ndarray, shape (L+R,L+R)
        Complex outgoing amplitudes for unit incident port amplitudes.
    left_count : int
        Number of retained modes in the first section.
    mismatch : ndarray, shape (sections-1,)
        Worst relative tangential field mismatch for single-sided unit
        inputs per interface. Compare at increased mode count.
    """

    scattering: np.ndarray
    left_count: int
    mismatch: np.ndarray

    @property
    def reflection(self) -> np.ndarray:
        """Return left-port reflected powers by output and input mode."""
        return abs(self.scattering[: self.left_count, : self.left_count]) ** 2

    @property
    def transmission(self) -> np.ndarray:
        """Return left-to-right transmitted powers by output and input mode."""
        return abs(self.scattering[self.left_count :, : self.left_count]) ** 2

    @property
    def power_error(self) -> np.ndarray:
        """Return outgoing minus incident power for every unit port excitation."""
        return np.sum(abs(self.scattering) ** 2, axis=0) - 1


def eigenmode_expansion(*, sections: Sequence[VectorModes], lengths: ArrayLike) -> EMEResult:
    """Cascade uniform guide sections using two-way mode matching.

    Parameters
    ----------
    sections : sequence of VectorModes
        Lossless, power-orthogonal, forward propagating modes at one wavelength
        on identical quadrature points. Use straight, z-reflection-symmetric
        materials and matching boundary conditions. Supply modes in port order.
    lengths : array_like, shape (sections,)
        Nonnegative lengths in m, including the first and last sections.
        Zero lengths place port reference planes at an interface.

    Returns
    -------
    EMEResult
        Power-normalized scattering amplitudes including multiple reflections.
        Only the supplied propagating modes participate. Evanescent fields and
        radiation continua are omitted. Check mismatch and mode truncation
        even when the scattering matrix conserves power.
    """
    return EMEPlan(sections=sections).solve(lengths=lengths)


class EMEPlan:
    """Precompute interface scattering for repeated length sweeps.

    Supply lossless sections on a common mesh as for eigenmode_expansion.
    With evanescent=True internal bases can additionally contain decaying
    modes normalized by reactive flux. Exterior ports must propagate.
    Higher box modes can approximate radiation only in a finite domain.
    No PML, material absorption, or continuous radiation spectrum is assumed.
    """

    def __init__(self, *, sections: Iterable[VectorModes], evanescent: bool = False):
        iterator = iter(sections)
        reference = next(iterator, None)
        if reference is None:
            raise ValueError("Provide at least one section")
        reference_weights = previous_e = previous_h = left = None
        self._indices = []
        self._interfaces = []
        self._wavelength = reference.wavelength
        for number, section in enumerate(chain((reference,), iterator)):
            if section._boundaries != reference._boundaries or section.wavelength != self._wavelength or section.physical_cells is not None or not section._eme_compatible:
                raise ValueError("EME requires matching symmetry, wavelength and straight lossless z-symmetric sections without PML")
            if section.space is not reference.space and (not np.array_equal(section.space.cells, reference.space.cells) or not np.array_equal(section.space.points, reference.space.points)):
                raise ValueError("EME requires identical transverse meshes")
            indices = section.effective_indices
            propagating = (indices.real > 1e-10) & (abs(indices.imag) <= 1e-9)
            decaying = (abs(indices.real) <= 1e-10) & (indices.imag > 1e-9)
            if not len(indices) or not np.all(propagating | (decaying & evanescent & (number > 0))):
                raise ValueError("Expected propagating ports and forward or explicitly enabled decaying internal modes")
            self._indices.append(np.where(propagating, indices.real, 1j * indices.imag))
            weights, electric, magnetic = section._integration_fields()
            if number and (not np.array_equal(weights, reference_weights) or not np.array_equal(reference._interpolation, section._interpolation)):
                raise ValueError("EME requires identical quadrature")
            scale = np.sqrt(weights[:, None, None] / 2)
            e = (electric[:, :2] * scale).reshape(-1, len(indices))
            h = (magnetic[:, 1::-1] * scale * np.array([1, -1])[None, :, None]).reshape(-1, len(indices))
            flux = h.conj().T @ e
            norm = np.sqrt(abs(flux.diagonal()))
            if not np.all(norm > 0):
                raise ValueError("Zero modal flux")
            e /= norm
            h /= norm
            gram = flux / norm[:, None] / norm
            reactive = gram.diagonal().imag
            expected = np.where(propagating, 1, 1j * np.sign(reactive))
            if not np.allclose(gram, np.diag(expected), atol=1e-5, rtol=0):
                raise ValueError("Retained modes must be forward and flux orthogonal")
            if not number:
                reference_weights = weights
            else:
                overlap = previous_h.conj().T @ e
                adjoint = overlap.conj().T
                right = np.diag(expected.conj())
                system = np.block([[left, -overlap], [adjoint, right]])
                drive = np.block([[-left, overlap], [adjoint, right]])
                interface = np.linalg.solve(system, drive)
                split = len(left)
                incoming_left, incoming_right = np.split(np.eye(len(interface)), [split])
                reflected, transmitted = np.split(interface, [split])
                error = 0.0
                for first, second, sign in ((previous_e, e, 1), (previous_h, h, -1)):
                    sums = np.zeros((3, len(interface)))
                    for start in range(0, len(first), 8192):
                        block = slice(start, start + 8192)
                        u = first[block] @ (incoming_left + sign * reflected)
                        v = second[block] @ (transmitted + sign * incoming_right)
                        for row, field in zip(sums, (u, v, u - v)):
                            row += np.sum(abs(field) ** 2, axis=0)
                    a, b, difference = np.sqrt(sums)
                    error = max(error, float(np.max(difference / np.maximum(a + b, np.finfo(float).tiny))))
                self._interfaces.append((interface, error))
            left = np.diag(expected)
            previous_e, previous_h = e, h

        if np.any(self._indices[-1].imag):
            raise ValueError("The final port must propagate")

    def solve(self, *, lengths: ArrayLike) -> EMEResult:
        """Cascade cached interfaces for nonnegative section lengths in metres."""
        lengths = _real(values=_magnitude(lengths, "m"), name="lengths")
        if lengths.shape != (len(self._indices),) or np.any(lengths < 0):
            raise ValueError("Provide one nonnegative length per section")
        left_count = len(self._indices[0])
        mismatch = []
        for number, (indices, length) in enumerate(zip(self._indices, lengths)):
            phase = np.diag(np.exp(2j * np.pi * indices * length / self._wavelength))
            if not number:
                s11 = s22 = np.zeros_like(phase)
                s21 = s12 = phase
                continue
            interface, error = self._interfaces[number - 1]
            mismatch.append(error)
            split = len(s22)
            r, t_back = interface[:split, :split], interface[:split, split:]
            t, r_back = interface[split:, :split], interface[split:, split:]
            # Eliminate internal reflections without growing exponentials.
            forward = np.linalg.solve(np.eye(split) - s22 @ r, np.hstack((s21, s22 @ t_back)))
            through, returning = np.split(forward, [left_count], axis=1)
            s11, s12, s21, s22 = (s11 + s12 @ r @ through, s12 @ (t_back + r @ returning) @ phase, phase @ t @ through, phase @ (r_back + t @ returning) @ phase)
        return EMEResult(scattering=np.block([[s11, s12], [s21, s22]]), left_count=left_count, mismatch=np.array(mismatch))


def adaptive_expansion(*, section_at, length: float, tolerance: float = 1e-3, max_sections: int = 64, evanescent: bool = False) -> tuple[EMEResult, dict]:
    """Double the number of midpoint slices until complex port amplitudes settle.

    section_at(z) returns VectorModes at axial position z in metres. End
    bases stay fixed. Require two successive maximum absolute changes below
    tolerance. Return the final result and convergence history. This checks
    axial discretization only. Refine the transverse basis separately.
    """
    length = float(_real(values=_magnitude(length, "m"), name="length").item())
    if not (length > 0 and 0 < tolerance < 1 and type(max_sections) is int and max_sections >= 4):
        raise ValueError("Check length, tolerance and section budget")
    first, last = section_at(0.0), section_at(length)
    previous = None
    changes = []
    count = 1
    while True:
        step = length / count
        plan = EMEPlan(sections=chain((first,), (section_at((i + 0.5) * step) for i in range(count)), (last,)), evanescent=evanescent)
        result = plan.solve(lengths=[0, *([step] * count), 0])
        if count > 1:
            changes.append(float(np.max(abs(result.scattering - previous))))
        converged = len(changes) >= 2 and max(changes[-2:]) <= tolerance
        if converged or 2 * count > max_sections:
            return result, dict(converged=converged, sections=count, changes=changes)
        previous = result.scattering
        count *= 2
