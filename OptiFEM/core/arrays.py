"""Validate numeric magnitudes before native assembly and solves."""

from collections.abc import Sequence
import numpy as np
from numpy.typing import ArrayLike


def _numeric(*, values: ArrayLike, name: str, allow_complex: bool = True) -> np.ndarray:
    """Convert finite SI magnitudes without discarding imaginary components."""
    if hasattr(values, "units"):
        raise TypeError(f"{name} requires numeric magnitudes without units")
    data = np.asarray(values)
    if data.dtype.kind not in ("iufc" if allow_complex else "iuf"):
        raise TypeError(f"{name} must contain {'numeric' if allow_complex else 'real numeric'} magnitudes")
    result = data.astype(np.complex128 if np.iscomplexobj(data) else np.float64, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def _real(*, values: ArrayLike, name: str) -> np.ndarray:
    """Require real values for geometry and real-valued solver inputs."""
    return _numeric(values=values, name=name, allow_complex=False)


def _block_widths(*, blocks: Sequence[int], size: int) -> list[int]:
    """Validate contiguous field sizes before extracting diagonal submatrices."""
    widths = np.asarray(blocks)
    if widths.ndim != 1 or widths.dtype.kind not in "iu" or len(widths) < 2 or np.any(widths <= 0) or sum(map(int, widths)) != size:
        raise ValueError("Provide at least two positive integer block widths summing to the matrix size")
    return widths.tolist()


def _workers(*, workers: int) -> int:
    """Validate the requested maximum number of assembly threads."""
    if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)) or not 1 <= workers <= 64:
        raise ValueError("workers must be an integer from 1 to 64")
    return int(workers)


def _coefficient(*, values: ArrayLike, count: int, name: str, allow_complex: bool = False) -> np.ndarray:
    """Broadcast a scalar or validate one value per integration cell."""
    result = _numeric(values=values, name=name, allow_complex=allow_complex)
    if result.ndim and result.shape != (count,):
        raise ValueError(f"{name} must be scalar or have shape ({count},)")
    return np.broadcast_to(result, (count,))


def _magnitude(values, unit, *, difference=False):
    """Convert Pint quantities at declared interfaces. Plain magnitudes already use the requested unit."""
    if hasattr(values, "units"):
        if not unit or not hasattr(values, "to") or not hasattr(values, "magnitude"):
            raise TypeError("Supply a Pint quantity and declare the expected unit")
        if difference and type(values)(0, values.units).to(unit).magnitude != 0:
            raise ValueError("Use a temperature difference in kelvin or delta degrees")
        return values.to(unit).magnitude
    if isinstance(values, (tuple, list)) and any(hasattr(v, "units") or isinstance(v, (tuple, list)) for v in values):
        return [_magnitude(v, unit, difference=difference) for v in values]
    return values
