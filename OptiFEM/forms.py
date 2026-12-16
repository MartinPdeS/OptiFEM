"""First-order simplex operators with explicit cell and interface ordering."""

import numpy as np
from numpy.typing import ArrayLike
from .space import FunctionSpace, SparseMatrix, _coefficient, _numeric


class AffineElements:
    """Cache physical basis gradients on linear triangles or tetrahedra.

    Parameters
    ----------
    space : FunctionSpace
        Affine mesh in meters. Cell indices follow the original connectivity.
    """

    def __init__(self, *, space: FunctionSpace):
        if space.order != 1:
            raise ValueError("Affine elements require first-order connectivity")
        self.space = space
        self.cells = space.cells
        self.dimension = space.points.shape[1]
        vertices = space.points[self.cells]
        inverse = np.linalg.inv(vertices[:, 1:] - vertices[:, :1])
        self.gradients = np.concatenate((-inverse.sum(axis=2, keepdims=True), inverse), axis=2).transpose(0, 2, 1)
        self.gradients.flags.writeable = False

    def gradient(self, *, values: ArrayLike) -> np.ndarray:
        """Return constant gradients per cell.

        Parameters
        ----------
        values : array_like
            Nodal scalar (N,) or vector (N, d) values.

        Returns
        -------
        ndarray
            Shape (T, d) or (T, d, d) with component before derivative axis, per meter.
        """
        data = _numeric(values=values, name="values")
        if data.shape not in ((len(self.space.points),), self.space.points.shape):
            raise ValueError("Expected one scalar or spatial vector per node")
        return np.einsum("ti...,tij->t...j", data[self.cells], self.gradients)

    def divergence(self, *, values: ArrayLike) -> np.ndarray:
        """Return divergence per cell for a nodal vector field.

        Parameters
        ----------
        values : array_like, shape (N, d)
            Vector values at mesh nodes.

        Returns
        -------
        ndarray, shape (T,)
            Divergence in field units per meter.
        """
        gradient = self.gradient(values=values)
        if gradient.ndim != 3:
            raise ValueError("Expected a vector field")
        return np.trace(gradient, axis1=1, axis2=2)

    def curl(self, *, values: ArrayLike) -> np.ndarray:
        """Return curl per cell for a nodal vector field.

        Parameters
        ----------
        values : array_like, shape (N, d)
            Vector values at mesh nodes.

        Returns
        -------
        ndarray
            Scalar z component in 2D or (T, 3) vectors in 3D, per meter.
        """
        gradient = self.gradient(values=values)
        if gradient.ndim != 3:
            raise ValueError("Expected a vector field")
        skew = gradient - gradient.transpose(0, 2, 1)
        return skew[:, 1, 0] if self.dimension == 2 else skew[:, [2, 0, 1], [1, 2, 0]]

    def assemble(self, *, local: ArrayLike) -> SparseMatrix:
        """Scatter local test-by-trial matrices into global nodal order.

        Parameters
        ----------
        local : array_like, shape (T, d+1, d+1)
            Real or complex contributions including integration weights.

        Returns
        -------
        SparseMatrix
            Assembled square operator.
        """
        entries = _numeric(values=local, name="local")
        if entries.shape != (*self.cells.shape, self.dimension + 1):
            raise ValueError("Invalid local block dimensions")
        rows = np.broadcast_to(self.cells[:, :, None], entries.shape)
        columns = np.broadcast_to(self.cells[:, None, :], entries.shape)
        return SparseMatrix.from_coo(size=len(self.space.points), rows=rows.ravel(), columns=columns.ravel(), values=entries.ravel())

    def tensor_stiffness(self, *, tensor: ArrayLike) -> SparseMatrix:
        """Integrate grad(test) · tensor · grad(trial).

        Parameters
        ----------
        tensor : array_like
            Constant (d, d) or cellwise (T, d, d) coefficient.

        Returns
        -------
        SparseMatrix
            Anisotropic operator, including nonsymmetric tensors.
        """
        weights = _numeric(values=tensor, name="tensor")
        shape = (self.dimension, self.dimension)
        if weights.shape not in (shape, (len(self.cells), *shape)):
            raise ValueError("Expected a spatial tensor or one per cell")
        weights = np.broadcast_to(weights, (len(self.cells), *shape))
        local = np.einsum("tai,tij,tbj->tab", self.gradients, weights, self.gradients)
        return self.assemble(local=local * self.space.measures[:, None, None])

    def advection(self, *, velocity: ArrayLike) -> SparseMatrix:
        """Integrate test times velocity dot grad(trial) without stabilization.

        Parameters
        ----------
        velocity : array_like
            Constant (d,) or cellwise (T, d) drift in meters per second.

        Returns
        -------
        SparseMatrix
            Galerkin transport operator in m**d/s.
        """
        drift = _numeric(values=velocity, name="velocity")
        if drift.shape not in ((self.dimension,), (len(self.cells), self.dimension)):
            raise ValueError("Invalid drift shape")
        local = (self.gradients * drift.reshape(-1, 1, self.dimension)).sum(axis=2)
        local *= self.space.measures[:, None] / (self.dimension + 1)
        return self.assemble(local=np.broadcast_to(local[:, None, :], (*self.cells.shape, self.dimension + 1)))

    def interface_mass(self, *, labels: ArrayLike, coefficient: float = 1) -> SparseMatrix:
        """Integrate a continuous trace once on each material interface.

        Parameters
        ----------
        labels : integer array_like, shape (T,)
            One material label per cell.
        coefficient : float
            Constant surface weight.

        Returns
        -------
        SparseMatrix
            Weighted internal mass matrix in m**(d-1) for unit weight.
        """
        regions = np.asarray(labels)
        if regions.shape != (len(self.cells),) or regions.dtype.kind not in "iu":
            raise ValueError("Expected one integer label per cell")
        d = self.dimension
        facets = np.sort(np.stack([np.delete(self.cells, i, axis=1) for i in range(d + 1)], axis=1).reshape(-1, d))
        order = np.lexsort(facets.T)
        same = np.all(facets[order[:-1]] == facets[order[1:]], axis=1)
        different = regions[order[:-1] // (d + 1)] != regions[order[1:] // (d + 1)]
        selected = facets[order[:-1][same & different]]
        vertices = self.space.points[selected]
        edges = vertices[:, 1:] - vertices[:, :1]
        measures = np.linalg.norm(edges[:, 0], axis=1) if d == 2 else 0.5 * np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1)
        weights = _coefficient(values=coefficient, count=len(selected), name="coefficient")
        local = (measures * weights)[:, None, None] * (1 + np.eye(d)) / (d * (d + 1))
        return SparseMatrix.from_coo(size=len(self.space.points), rows=np.broadcast_to(selected[:, :, None], local.shape).ravel(), columns=np.broadcast_to(selected[:, None, :], local.shape).ravel(), values=local.ravel())
