"""Separable scalar solves on a uniform tetrahedral box."""

import numpy as np
from .core.arrays import _real


class BoxPoisson:
    """Reusable fast diagonalization for a homogeneous Dirichlet box.

    Parameters
    ----------
    size : array_like, shape (3,)
        Positive side lengths in metres.
    shape : tuple of int
        Numbers of nodes along x, y and z, each at least three.

    Notes
    -----
    For the uniform six-tetrahedron split, the P1 interior stiffness
    divided by cell volume is the Cartesian seven-point Laplacian.
    Load density is lumped at nodes. All six faces must be prescribed.
    No coordinates, connectivity or sparse matrix are materialized.
    """

    def __init__(self, *, size, shape):
        counts = np.asarray(shape)
        lengths = _real(values=size, name="size")
        if counts.shape != (3,) or counts.dtype.kind not in "iu" or min(counts) < 3 or lengths.shape != (3,) or min(lengths) <= 0:
            raise ValueError("Provide three positive lengths and three node counts >= 3.")
        self.shape = tuple(map(int, counts))
        self.spacing = lengths / (counts - 1)
        self.tetrahedra = 6 * (self.shape[0] - 1) * (self.shape[1] - 1) * (self.shape[2] - 1)
        self._spectra = [(2 * np.sin(np.pi * np.arange(1, n - 1) / (2 * (n - 1))) / h) ** 2 for n, h in zip(self.shape, self.spacing)]

    @staticmethod
    def _sine(*, data, axis):
        """Apply the orthonormal type-I discrete sine transform in slabs."""
        lines = np.moveaxis(data, axis, -1)
        n = lines.shape[-1]
        batch = max(1, 262144 // (lines.shape[1] * n))
        for start in range(0, len(lines), batch):
            block = lines[start : start + batch]
            odd = np.zeros((*block.shape[:-1], 2 * (n + 1)))
            odd[..., 1 : n + 1] = block
            odd[..., n + 2 :] = -block[..., ::-1]
            block[...] = np.fft.rfft(odd, axis=-1).imag[..., 1:-1] / (-np.sqrt(2 * (n + 1)))

    def solve(self, *, source, coefficient, boundary=0.0):
        """Solve minus divergence of coefficient times gradient equal to source.

        Parameters
        ----------
        source : scalar or array_like
            Power density (W/m³) or charge density (C/m³), broadcast to shape.
        coefficient : float
            Positive thermal conductivity (W/m/K) or absolute permittivity (F/m).
        boundary : scalar or array_like
            Prescribed temperature (K) or potential (V), broadcast to shape.
            Only boundary samples are used.

        Returns
        -------
        ndarray
            Temperature or potential on the full (x, y, z) grid.
        """
        if not np.isscalar(coefficient) or not 0 < coefficient < np.inf:
            raise ValueError("Expected a finite positive scalar coefficient.")
        field = np.broadcast_to(_real(values=boundary, name="boundary"), self.shape).copy()
        interior = field[1:-1, 1:-1, 1:-1]
        interior[:] = np.broadcast_to(_real(values=source, name="source"), self.shape)[1:-1, 1:-1, 1:-1] / coefficient
        for axis, h in enumerate(self.spacing):
            faces = np.moveaxis(field, axis, 0)
            rows = np.moveaxis(interior, axis, 0)
            rows[0] += faces[0, 1:-1, 1:-1] / h**2
            rows[-1] += faces[-1, 1:-1, 1:-1] / h**2
        for axis in range(3):
            self._sine(data=interior, axis=axis)
        x, y, z = self._spectra
        plane = y[:, None] + z
        for layer, eigenvalue in zip(interior, x):
            layer /= plane + eigenvalue
        for axis in reversed(range(3)):
            self._sine(data=interior, axis=axis)
        return field
