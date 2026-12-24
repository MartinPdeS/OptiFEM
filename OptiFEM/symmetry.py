"""Rotationally periodic Maxwell traces and fitted circular sectors."""

from dataclasses import dataclass
import numpy as np
from .space import FunctionSpace, SparseMatrix
from .core.arrays import _real


@dataclass(frozen=True, kw_only=True)
class Rotation:
    """Cyclic symmetry for a sector from +x towards +y.

    Parameters
    ----------
    sectors : int
        Number of repeated wedges around the origin, at least two.
    harmonic : int
        Signed angular order modulo sectors. The second radial face
        equals the rotated first face times exp(2 pi i harmonic / sectors).
    """

    sectors: int
    harmonic: int = 0

    def __post_init__(self):
        """Require a finite cyclic group and an integer phase class."""
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (self.sectors, self.harmonic)) or self.sectors < 2:
            raise ValueError("Expected integer harmonic and at least two sectors")

    @property
    def phase(self) -> complex:
        """Return the scalar phase for one positive rotation."""
        return np.exp(2j * np.pi * (self.harmonic % self.sectors) / self.sectors)

    def seam(self, *, space: FunctionSpace) -> list:
        """Match corner nodes by radius on two straight conforming rays."""
        vertices = np.unique(space.cells[:, :3])
        points = space.points[vertices]
        radii = np.linalg.norm(points, axis=1)
        tolerance = radii.max() * 1e-11
        rays = []
        for angle in (0, 2 * np.pi / self.sectors):
            direction = np.array([np.cos(angle), np.sin(angle)])
            along = points @ direction
            indices = np.flatnonzero((along >= -tolerance) & (abs(points @ np.array([-direction[1], direction[0]])) < tolerance))
            rays.append(indices[np.argsort(radii[indices])])
        first, last = rays
        if len(first) < 2 or len(first) != len(last) or first[0] != last[0] or np.any(abs(radii[first] - radii[last]) > tolerance):
            raise ValueError("Expected matching radial boundaries starting at the origin")
        return vertices[np.column_stack(rays)].tolist()


class CyclicProjection:
    """Complex constraint map from independent to full sector coefficients."""

    def __init__(self, *, plan, rotation: Rotation, tensor: bool):
        indices = np.asarray(plan.transverse_indices, dtype=int) if tensor else np.empty(0, dtype=int)
        extra = {index: plan.size + i for i, index in enumerate(indices)}
        size = plan.size + len(extra)
        parents = np.arange(size)
        phase = np.ones(size, dtype=complex)
        for source, target, sign in plan.rotation_pairs:
            if source == target:
                # The on-axis longitudinal scalar vanishes in a nontrivial class.
                if rotation.harmonic % rotation.sectors:
                    phase[target] = 0
                continue
            parents[target] = source
            phase[target] = sign * rotation.phase
            if source in extra:
                parents[extra[target]] = extra[source]
                phase[extra[target]] = phase[target]
        independent = (parents == np.arange(size)) & (phase != 0)
        self.size = int(independent.sum())
        self.indices = np.maximum(np.cumsum(independent)[parents] - 1, 0)
        self.phase = phase

    def reduce(self, *, matrix: SparseMatrix) -> SparseMatrix:
        """Apply the conjugate Galerkin projection P* A P in COO form."""
        values, columns, offsets = matrix._operator.csr()
        rows = np.repeat(np.arange(len(self.indices)), np.diff(offsets))
        return SparseMatrix.from_coo(size=self.size, rows=self.indices[rows], columns=self.indices[columns], values=self.phase[rows].conj() * values * self.phase[columns])


def sector_mesh(*, core_radius: float, outer_radius: float, resolution: int, sectors: int, order: int = 2, start_angle: float = 0) -> FunctionSpace:
    """Build a wedge with matching radial edges and fitted circular interfaces.

    Parameters
    ----------
    core_radius, outer_radius : float
        Interface and exterior radii in m.
    resolution : int
        Number of radial intervals in the core.
    sectors : int
        Number of identical sectors in a circle.
    order : int
        Linear or quadratic geometry degree.
    start_angle : float
        Initial angle in radians. Use zero with Rotation.

    Returns
    -------
    FunctionSpace
        Positive-angle triangular sector with the origin as first node.
    """
    rotation = Rotation(sectors=sectors)
    core_radius, outer_radius, start_angle = _real(values=[core_radius, outer_radius, start_angle], name="sector geometry")
    if not 0 < core_radius < outer_radius or isinstance(resolution, bool) or not isinstance(resolution, (int, np.integer)) or resolution < 2 or order not in (1, 2):
        raise ValueError("Invalid sector dimensions, resolution or degree")
    layers = int(np.ceil(resolution * np.log(outer_radius / core_radius)))
    radii = np.r_[np.linspace(0, core_radius, resolution + 1)[1:], np.geomspace(core_radius, outer_radius, layers + 1)[1:]]
    points = [[0.0, 0.0]]
    cells = []
    previous = 0
    for ring, radius in enumerate(radii, 1):
        count = max(2, int(np.ceil(8 * min(ring, resolution) / rotation.sectors)))
        angle = start_angle + np.linspace(0, 2 * np.pi / sectors, count + 1)
        coordinates = radius * np.column_stack((np.cos(angle), np.sin(angle)))
        coordinates[abs(coordinates) < 1e-14 * radius] = 0
        start = len(points)
        points.extend(coordinates)
        inner = start - previous - 1
        i = j = 0
        while i < previous or j < count:
            if i == previous or (j < count and (2 * j + 1) * previous <= (2 * i + 1) * count):
                cells.append([inner + i, start + j, start + j + 1])
                j += 1
            else:
                cells.append([inner + i, start + j, inner + i + 1])
                i += 1
        previous = count
    mesh = FunctionSpace(points=points, cells=cells)
    return mesh if order == 1 else mesh.quadratic(circular_radii=[core_radius, outer_radius])
