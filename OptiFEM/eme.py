"""Bidirectional eigenmode expansion on a common transverse mesh."""

from collections.abc import Sequence
from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike
from .maxwell import VectorModes
from .core.arrays import _real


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
    lengths = _real(values=lengths, name="lengths")
    if not sections or lengths.shape != (len(sections),) or np.any(lengths < 0):
        raise ValueError("Provide one nonnegative length per section")
    reference = sections[0]
    wavelength = reference.wavelength
    left_count = len(reference.effective_indices)
    mismatch = []
    reference_weights = previous_e = previous_h = None
    for number, (section, length) in enumerate(zip(sections, lengths)):
        if section._boundaries != reference._boundaries:
            raise ValueError("EME requires matching symmetry classes")
        if section.wavelength != wavelength or section.physical_cells is not None or not section._eme_compatible:
            raise ValueError("EME requires a common wavelength and straight z-symmetric sections without PML")
        indices = section.effective_indices
        if np.any(indices.real <= 0) or np.any(abs(indices.imag) > 1e-9):
            raise ValueError("Expected lossless forward propagating modes")
        if section.space is not reference.space and (not np.array_equal(section.space.cells, reference.space.cells) or not np.array_equal(section.space.points, reference.space.points)):
            raise ValueError("EME requires identical transverse meshes")
        weights, electric, magnetic = section.normalized()._integration_fields()
        if number and (not np.array_equal(weights, reference_weights) or not np.array_equal(reference._interpolation, section._interpolation)):
            raise ValueError("EME requires identical quadrature")
        # Tangential fields weighted for the half-power cross product.
        scale = np.sqrt(weights[:, None, None] / 2)
        e = (electric[:, :2] * scale).reshape(-1, len(indices))
        h = (magnetic[:, [1, 0]] * np.array([1, -1])[None, :, None] * scale).reshape(-1, len(indices))
        identity = np.eye(len(indices))
        if not np.allclose(h.conj().T @ e, identity, atol=1e-5, rtol=0):
            raise ValueError("Retained modes must be power orthogonal")
        phase = np.diag(np.exp(2j * np.pi * indices.real * length / wavelength))
        if number == 0:
            reference_weights = weights
            s11 = s22 = np.zeros_like(phase)
            s21 = s12 = phase
        else:
            # Project E continuity on the left H basis, H continuity on
            # the right E basis. Backward propagation reverses transverse H.
            overlap = previous_h.conj().T @ e
            adjoint = overlap.conj().T
            left_identity = np.eye(overlap.shape[0])
            system = np.block([[left_identity, -overlap], [adjoint, identity]])
            drive = np.block([[-left_identity, overlap], [adjoint, identity]])
            interface = np.linalg.solve(system, drive)
            split = len(left_identity)
            r, t_back = interface[:split, :split], interface[:split, split:]
            t, r_back = interface[split:, :split], interface[split:, split:]
            incoming_left, incoming_right = np.split(np.eye(len(interface)), [split])
            reflected, transmitted = np.split(interface, [split])
            errors = []
            for first, second in ((previous_e @ (incoming_left + reflected), e @ (transmitted + incoming_right)), (previous_h @ (incoming_left - reflected), h @ (transmitted - incoming_right))):
                norm = np.linalg.norm(first, axis=0) + np.linalg.norm(second, axis=0)
                errors.append(np.max(np.linalg.norm(first - second, axis=0) / np.maximum(norm, np.finfo(float).tiny)))
            mismatch.append(max(errors))
            # Redheffer star product eliminates internal counterpropagating waves.
            forward = np.linalg.solve(left_identity - s22 @ r, np.hstack((s21, s22 @ t_back)))
            through, returning = np.split(forward, [left_count], axis=1)
            s11, s12, s21, s22 = (s11 + s12 @ r @ through, s12 @ (t_back + r @ returning) @ phase, phase @ t @ through, phase @ (r_back + t @ returning) @ phase)
        previous_e, previous_h = e, h
    return EMEResult(scattering=np.block([[s11, s12], [s21, s22]]), left_count=left_count, mismatch=np.array(mismatch))
