Fitting separated spheres to a tolerance
=========================================

A finer background grid can give a coarser interface. Longest-edge
bisection changes spacing in discrete steps. For spherical inclusions,
specify both a maximum surface deviation in metres and a maximum relative
volume error. The following example accepts a deviation of 0.3 mm and
a volume error of 0.1% for a sphere of radius 240 mm.

.. code-block:: python

   from OptiFEM.fitted_spheres import FitError, fitted_sphere_mesh

   try:
       fit = fitted_sphere_mesh(
           size=(1, 1, 1),
           spheres={"insert": ((0.46, 0.53, 0.52), 0.24)},
           resolution=1 / 12,
           relative_volume_error=0.001,
           max_deviation=0.0003,
           max_cells=350_000,
           max_passes=5,
       )
   except FitError as error:
       print(error.history)
       raise
   for step in fit.history:
       for region in step.regions:
           print(step.cells, region.name, region.target_spacing,
                 region.relative_volume_error, region.max_deviation)
   space = fit.space

The inputs are a rectangular box and a mapping from material names to
centre and radius pairs. Each sphere must clear the box and all other
spheres. Use the existing Sample API to model intersections or cutouts.
The result uses linear tetrahedra and has one label for each sphere.
Zero denotes the background. No field solution is calculated during
the fitting loop.

What the test measures
----------------------

Each pass extracts the boundary of each material from tetrahedron
incidence. The checker requires paired surface edges and tests the sphere
centre against every outward face plane. The largest distance from the
centre on a flat triangle occurs at a vertex. The smallest occurs at
the orthogonal projection onto the triangle plane if it falls inside,
or on a closed edge otherwise. The largest absolute deviation from the
requested radius across those extrema is compared with the distance
tolerance. The sum of cell volumes is compared with 4πr³/3.
These floating-point checks assume a conforming mesh. They do not
certify all possible remote intersections.

A failed material receives a tighter local spacing using the inverse
square root of its largest normalized error, with a safety factor of
0.9 and a spacing multiplier clipped to [0.30, 0.75]. The next pass
rebuilds the whole mesh and checks every material again. A neighboring
region may change through conformity. The initial local target is a
quarter of the radius. The background spacing and narrow-gap sizing
can also control the actual grid.

If required splits exceed the tetrahedron budget, or the pass limit is
reached, FitError carries all completed measurements. No failed mesh
is accepted. Geometrically invalid inputs raise ValueError. The general
Sample.mesh method also accepts max_cells. This counts tetrahedra,
not memory or quadratic field degrees of freedom.

In this example, the default grid had 32,989 cells and 1.848% volume
error. The third pass had 256,572 cells, 0.0685% volume error and a
maximum radial deviation of 0.1732 mm. Check field convergence separately,
particularly with high material contrast or narrow gaps.
