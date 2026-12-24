"""Optical cross sections in meters. Materials follow Waveguide conventions."""

import numpy as np
from .materials import Material
from .meshes import fiber_mesh
from .symmetry import sector_mesh
from .core.arrays import _real
from .waveguide import Waveguide, WaveguideMesh, _material


class StepIndexFiber(Waveguide):
    """Circular core and cladding with a conducting outer circle.

    Parameters
    ----------
    core_radius, outer_radius : float
        Interface and computational radii in meters.
    core, cladding : material
        Isotropic index specifications.
    resolution : int
        Radial intervals in the core.
    geometry_order : int
        Two fits the edge nodes to both circles. One uses straight chords.
        This is independent of the field order in solve.
    """

    radial_mesh = True

    def __init__(self, *, core_radius: float, outer_radius: float, core, cladding="silica", resolution: int = 5, geometry_order: int = 2):
        if not 0 < core_radius < outer_radius:
            raise ValueError("Require 0 < core_radius < outer_radius")
        super().__init__(size=(2 * outer_radius,) * 2, background=cladding, resolution=resolution)
        self.core = _material(value=core)
        self.core_radius = core_radius
        self.geometry_order = geometry_order

    def _add(self, **kwargs):
        """Keep the fitted circular topology separate from cut-cell geometries."""
        raise ValueError("Use Waveguide for additional material regions")

    def mesh(self, *, resolution=None, rotation=None, symmetry_x=None, symmetry_y=None) -> WaveguideMesh:
        """Return a fitted radial mesh with core label one and cladding label zero."""
        settings = dict(core_radius=self.core_radius, outer_radius=self.size[0] / 2, resolution=self.resolution if resolution is None else resolution, order=self.geometry_order)
        if rotation is not None:
            space = sector_mesh(**settings, sectors=rotation.sectors)
        elif symmetry_x or symmetry_y:
            space = sector_mesh(**settings, sectors=4 if symmetry_x and symmetry_y else 2, start_angle=-np.pi / 2 if symmetry_x and not symmetry_y else 0)
        else:
            space = fiber_mesh(**settings)
        radii = np.linalg.norm(space.points[space.cells[:, :3]], axis=2)
        labels = (radii.max(axis=1) <= self.core_radius * (1 + 1e-12)).astype(int)
        return WaveguideMesh(space=space, labels=labels, names=("cladding", "core"), models=(self.background, self.core))


class GradedIndexFiber(StepIndexFiber):
    """Power-law radial squared-index profile with a piecewise constant core.

    The center index is core, the edge index is cladding. Exponent two
    gives parabolic permittivity. Each radial shell samples its midpoint.
    """

    def __init__(self, *, exponent: float = 2, **options):
        super().__init__(**options)
        if not np.isfinite(exponent) or exponent <= 0:
            raise ValueError("Expected positive profile exponent")
        self.exponent = exponent

    def mesh(self, *, resolution=None, rotation=None, symmetry_x=None, symmetry_y=None) -> WaveguideMesh:
        """Return one material per core shell for the requested radial resolution."""
        level = self.resolution if resolution is None else resolution
        section = super().mesh(resolution=level, rotation=rotation, symmetry_x=symmetry_x, symmetry_y=symmetry_y)
        labels = section.labels.copy()
        inside = labels == 1
        radius = np.linalg.norm(section.space.points[section.space.cells[inside, :3]], axis=2).max(axis=1)
        labels[inside] = np.rint(radius * level / self.core_radius).astype(int)
        models = [self.background]
        for shell in range(level):
            fraction = ((shell + 0.5) / level) ** self.exponent
            models.append(Material(index=lambda wave, f=fraction: np.sqrt((1 - f) * self.core(wavelength=wave) ** 2 + f * self.background(wavelength=wave) ** 2)))
        return WaveguideMesh(space=section.space, labels=labels, names=("cladding", *(f"shell_{i + 1}" for i in range(level))), models=tuple(models))


class RingCoreFiber(Waveguide):
    """Annular core with concentric radii in meters inside a rectangular box."""

    def __init__(self, *, inner_radius, outer_radius, core, size, cladding="silica", resolution=32):
        if not 0 < inner_radius < outer_radius:
            raise ValueError("Invalid annulus")
        super().__init__(size=size, background=cladding, resolution=resolution)
        self.add_circle(name="ring", radius=outer_radius, material=core)
        self.add_circle(name="center", radius=inner_radius, material=cladding)


class MulticoreFiber(Waveguide):
    """Equal circular cores at positions of shape (N,2) in meters."""

    def __init__(self, *, positions, core_radius, core, size, cladding="silica", resolution=32):
        super().__init__(size=size, background=cladding, resolution=resolution)
        centers = _real(values=positions, name="positions")
        if centers.ndim != 2 or centers.shape[1] != 2 or not len(centers):
            raise ValueError("Expected a nonempty array of center coordinates")
        for number, center in enumerate(centers):
            if np.any(np.linalg.norm(centers[:number] - center, axis=1) < 2 * core_radius):
                raise ValueError("Overlapping fiber cores")
            self.add_circle(name=f"core_{number}", radius=core_radius, position=center, material=core)


class PhotonicCrystalFiber(Waveguide):
    """Hexagonal lattice of circular inclusions with an omitted central site.

    Parameters
    ----------
    pitch, hole_diameter : float
        Center spacing and inclusion diameter in meters.
    rings : int
        Number of complete rings.
    background, inclusion : material
        Host and hole materials.
    size : pair of float, optional
        Box dimensions in meters. Defaults to two pitches of padding.
    resolution : int
        Nominal long-axis subdivisions before interface insertion.
    """

    def __init__(self, *, pitch, hole_diameter, rings, background="silica", inclusion="vacuum", size=None, resolution=32):
        if isinstance(rings, bool) or not isinstance(rings, (int, np.integer)) or rings < 1 or not 0 < hole_diameter < pitch:
            raise ValueError("Require positive rings and 0 < diameter < pitch")
        super().__init__(size=(2 * (rings + 2) * pitch,) * 2 if size is None else size, background=background, resolution=resolution)
        for i in range(-rings, rings + 1):
            for j in range(-rings, rings + 1):
                if 0 < max(abs(i), abs(j), abs(i + j)) <= rings:
                    center = np.array([i + j / 2, np.sqrt(3) * j / 2]) * pitch
                    if np.any(2 * abs(center) + hole_diameter >= self.size):
                        raise ValueError("Domain clips the lattice")
                    self.add_circle(name=f"hole_{i}_{j}", radius=hole_diameter / 2, position=center, material=inclusion)


class HollowCoreFiber(Waveguide):
    """Hollow cylindrical bore of radius core_radius in a uniform host."""

    def __init__(self, *, core_radius, size, cladding="silica", core="vacuum", resolution=32):
        super().__init__(size=size, background=cladding, resolution=resolution)
        self.add_circle(name="bore", radius=core_radius, material=core)


class AntiresonantFiber(Waveguide):
    """Single ring of nonoverlapping hollow capillaries in a gas background.

    Radii, wall thickness and box dimensions are in meters. The core radius
    is the distance from the center to the nearest outside capillary wall.
    """

    def __init__(self, *, core_radius, tube_radius, wall_thickness, tubes, size, glass="silica", gas="vacuum", resolution=48):
        super().__init__(size=size, background=gas, resolution=resolution)
        if not isinstance(tubes, (int, np.integer)) or tubes < 3 or not 0 < wall_thickness < tube_radius or core_radius <= 0:
            raise ValueError("Invalid capillary dimensions")
        distance = core_radius + tube_radius
        if tube_radius > distance * np.sin(np.pi / tubes):
            raise ValueError("Capillaries overlap")
        for number, angle in enumerate(np.arange(tubes) * 2 * np.pi / tubes):
            position = distance * np.array([np.cos(angle), np.sin(angle)])
            self.add_circle(name=f"tube_{number}", radius=tube_radius, material=glass, position=position)
            self.add_circle(name=f"bore_{number}", radius=tube_radius - wall_thickness, material=gas, position=position)


class PANDAFiber(Waveguide):
    """Core and two circular rods along x, with lengths in meters.

    Rods are optical materials only. Mechanical stress is not calculated.
    """

    def __init__(self, *, core_radius, core, rod_radius, offset, rod, size, cladding="silica", resolution=32):
        super().__init__(size=size, background=cladding, resolution=resolution)
        if offset <= core_radius + rod_radius:
            raise ValueError("Rods must clear the core")
        self.add_circle(name="core", radius=core_radius, material=core)
        for sign in (-1, 1):
            self.add_circle(name=f"rod_{sign}", radius=rod_radius, position=(sign * offset, 0), material=rod)


class BowTieFiber(Waveguide):
    """Core and two opposed trapezoidal optical regions, without a stress model."""

    def __init__(self, *, core_radius, core, inner, outer, half_angle, rod, size, cladding="silica", resolution=32):
        super().__init__(size=size, background=cladding, resolution=resolution)
        if not core_radius < inner < outer or not 0 < half_angle < np.pi / 2:
            raise ValueError("Invalid bow-tie extent or half angle in radians")
        self.add_circle(name="core", radius=core_radius, material=core)
        slope = np.tan(half_angle)
        for sign in (-1, 1):
            vertices = [[sign * x, y * x * slope] for x, y in [(inner, -1), (outer, -1), (outer, 1), (inner, 1)]]
            self.add_polygon(name=f"rod_{sign}", vertices=vertices, material=rod)


class DShapedFiber(Waveguide):
    """Fiber truncated by a polished plane at x=flat in meters."""

    def __init__(self, *, core_radius, outer_radius, flat, core, size, cladding="silica", background="vacuum", resolution=32):
        super().__init__(size=size, background=background, resolution=resolution)
        if not core_radius < flat < outer_radius:
            raise ValueError("Expected a plane crossing only the cladding")
        self.add_circle(name="cladding", radius=outer_radius, material=cladding)
        self.add_circle(name="core", radius=core_radius, material=core)
        self._add(name="polish", material=background, anchors=[(flat, 0)], level_set=lambda points: flat - points[:, 0])


class StripWaveguide(Waveguide):
    """Centered rectangular core of width and height in meters."""

    def __init__(self, *, width, height, core, size, background="silica", resolution=32):
        super().__init__(size=size, background=background, resolution=resolution)
        self.add_rectangle(name="strip", width=width, height=height, material=core)


class RibWaveguide(Waveguide):
    """Centered raised rib on a laterally continuous slab, dimensions in meters."""

    def __init__(self, *, width, height, slab_height, core, size, background="silica", resolution=32):
        super().__init__(size=size, background=background, resolution=resolution)
        if not 0 < slab_height < height:
            raise ValueError("Require slab thinner than total height")
        bottom = -height / 2
        top = bottom + slab_height
        self._add(name="slab", material=core, anchors=[(0, bottom), (0, top)], level_set=lambda points: np.maximum(bottom - points[:, 1], points[:, 1] - top))
        self.add_rectangle(name="rib", width=width, height=height - slab_height, position=(0, slab_height / 2), material=core)


class DirectionalCoupler(Waveguide):
    """Two parallel identical rectangular guides separated by a clear gap in meters."""

    def __init__(self, *, width, height, gap, core, size, background="silica", resolution=32):
        super().__init__(size=size, background=background, resolution=resolution)
        if gap <= 0:
            raise ValueError("Expected a positive gap")
        for sign in (-1, 1):
            self.add_rectangle(name=f"rail_{sign}", width=width, height=height, material=core, position=(sign * (width + gap) / 2, 0))


class SlotWaveguide(DirectionalCoupler):
    """Two rectangular rails separated by an independently specified slot material."""

    def __init__(self, *, slot, **options):
        super().__init__(**options)
        self.add_rectangle(name="slot", width=options["gap"], height=options["height"], material=slot)


class MultilayerWaveguide(Waveguide):
    """Centered stack of (thickness in meters, material) pairs from bottom to top."""

    def __init__(self, *, layers, size, background="vacuum", resolution=32):
        super().__init__(size=size, background=background, resolution=resolution)
        layers = tuple(layers)
        total = sum(height for height, _ in layers)
        if not layers or total > self.size[1]:
            raise ValueError("Expected a stack fitting inside the box")
        low = -total / 2
        for number, (height, model) in enumerate(layers):
            high = low + height
            if not np.isfinite(height) or height <= 0:
                raise ValueError("Expected positive finite layer thickness")
            self._add(name=f"layer_{number}", material=model, anchors=[(0, low), (0, high)], level_set=lambda points, a=low, b=high: np.maximum(a - points[:, 1], points[:, 1] - b))
            low = high


class HybridPlasmonicWaveguide(Waveguide):
    """Dielectric strip separated from a continuous metal half-space by a gap."""

    def __init__(self, *, width, height, gap, core, metal, size, background="silica", resolution=32):
        super().__init__(size=size, background=background, resolution=resolution)
        boundary = -height / 2 - gap
        if gap <= 0 or boundary <= -self.size[1] / 2:
            raise ValueError("Metal boundary must be inside the box below the core")
        self._add(name="metal", material=metal, anchors=[(0, boundary)], level_set=lambda points: points[:, 1] - boundary)
        self.add_rectangle(name="strip", width=width, height=height, material=core)


class SuspendedWaveguide(StripWaveguide):
    """Dielectric strip suspended in vacuum without supports."""

    def __init__(self, *, width, height, core, size, resolution=32):
        super().__init__(width=width, height=height, core=core, size=size, background="vacuum", resolution=resolution)


class SubwavelengthArray(Waveguide):
    """Finite transverse array of strips invariant along propagation.

    The user sets the pitch relative to wavelength. Longitudinal gratings
    require a different solver.
    """

    def __init__(self, *, pitch, width, height, count, core, size, background="silica", resolution=32):
        super().__init__(size=size, background=background, resolution=resolution)
        if not isinstance(count, (int, np.integer)) or count < 1 or not 0 < width < pitch or (count - 1) * pitch + width > self.size[0]:
            raise ValueError("Invalid transverse array")
        for number in range(count):
            self.add_rectangle(name=f"strip_{number}", width=width, height=height, position=((number - (count - 1) / 2) * pitch, 0), material=core)
