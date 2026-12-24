"""OptiFEM adapter for Scientific-CAD model construction."""

from .core.geometry import CAD as SolidModel
from .meshes import from_gmsh
import numpy as np


class CAD(SolidModel):
    """Build CAD geometry in model units and return native SI spaces."""

    def mesh(self, *, regions, spacing, sizes=None, curvature=24, optimize=True, order=1, workers=1, gaps=()):
        """Fragment overlapping regions and generate conforming Delaunay tetrahedra.

        Parameters
        ----------
        regions : dict
            Names to lists of solid tags. Later entries win overlaps.
            Include all volumes, including any surrounding matrix.
        spacing : float
            Maximum edge length target in model units.
        sizes : dict, optional
            Region to local size near its surfaces, graded to the bulk
            over three bulk intervals. Distances use model units.
        workers : int
            Thread budget for Gmsh.
        gaps : sequence
            Region pairs and requested gap intervals, as in generate.
        curvature : int
            Target number of segments per circle.
        optimize : bool
            Apply tetrahedral quality optimization.
        order : {1, 2}
            Quadratic elements follow CAD surfaces including internal
            interfaces. Refine the linear grid if curvature folds an element.

        Returns
        -------
        FunctionSpace
            Independent tetrahedra with region labels, in metres.
        """
        self.generate(regions=regions, spacing=spacing, sizes=sizes, curvature=curvature, optimize=optimize, order=order, workers=workers, gaps=gaps)
        return from_gmsh(model=self.model, scale=self.unit)

    def ring_mesh(self, *, ring, spacing, gap_intervals=3, margin=None, order=1):
        """Fit a Microring and bus in a dielectric box using SI input lengths.

        Parameters
        ----------
        ring : Microring
            Ring and bus with the same rectangular cross section.
        spacing, margin : float
            Bulk size and cladding clearance in metres.
        gap_intervals : int
            Target number of edges across the coupling gap.
        order : {1, 2}
            Spatial order for the thermal or electrostatic field.

        Returns
        -------
        FunctionSpace
            Three labelled regions named host, ring and bus.
        """
        if type(gap_intervals) is not int or gap_intervals < 1:
            raise ValueError("Use a positive gap subdivision count")
        radius, width, height, gap = [v / self.unit for v in (ring.radius, ring.width, ring.height, ring.gap)]
        clearance = (margin if margin is not None else ring.width) / self.unit
        if not 0 < clearance < np.inf or not 0 < spacing < np.inf:
            raise ValueError("Check clearance and spacing")
        inside = radius - width / 2
        outside = radius + width / 2
        extent = outside + clearance
        profile = self.profile(points=[(inside, 0, 0), (outside, 0, 0), (outside, 0, height), (inside, 0, height)])
        annulus = self.revolve(surface=profile)
        bus = self.occ.addBox(-extent, outside + gap, 0, 2 * extent, width, height)
        host = self.occ.addBox(-extent, -extent, -clearance, 2 * extent, 2 * extent + gap + width, height + 2 * clearance)
        size = min(spacing / self.unit, width / 2, height, gap / gap_intervals)
        return self.mesh(order=order, regions={"host": [host], "ring": annulus, "bus": [bus]}, spacing=spacing / self.unit, sizes={"ring": size, "bus": size}, curvature=max(24, int(np.ceil(2 * np.pi * np.sqrt(radius / gap)))))
