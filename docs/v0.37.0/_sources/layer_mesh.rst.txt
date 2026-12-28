Grading a rectangular waveguide mesh
====================================

Use ``layer_mesh`` when the field varies rapidly across horizontal films.
It returns a labelled ``WaveguideMesh`` and leaves the default waveguide
mesher unchanged. This example computes the fundamental scalar mode of
a lossless slab in a finite box. All lengths are in metres.

.. code-block:: python

    from OptiFEM import Waveguide, solve_modes
    from OptiFEM.layer_mesh import layer_mesh

    guide = Waveguide(size=(4e-6, 6e-6), background=1.44)
    guide.add_rectangle(name="core", width=4e-6, height=0.4e-6, material=3.45)
    wavelength = 1.55e-6
    for growth in (1.0, 1.3):
        mesh = layer_mesh(guide=guide, shape=(40, 60), growth=growth, layers=4)
        indices = mesh.refractive_index(wavelength=wavelength)
        effective, _ = solve_modes(
            space=mesh.space, wavelength=wavelength, refractive_index=indices.real
        )
        print(len(mesh.space.cells), effective[0])

Choosing row heights
--------------------

The mesh has exactly ``2 * nx * ny`` linear triangles. Projecting each
rectangle edge across the box fixes the interfaces before distributing
intervals by length. Each distinct span gets at least one interval.
Spacing in x is uniform within each span. In each y span the first and
last rows are thinnest. Heights grow inward by ``growth`` for up to
``layers`` steps, then stay constant. For example, nine intervals with
two steps and growth 1.5 have relative heights
1, 1.5, 2.25, 2.25, 2.25, 2.25, 2.25, 1.5, 1.
With just one or two intervals there is no grading. Increase ``ny`` to
resolve thin films. Large growth factors can create slender elements
and worsen conditioning. Check convergence of the observable of interest.

Only axis-aligned rectangles are supported, including continuous films
in ``MultilayerWaveguide`` and ``RibWaveguide``. The domain clips rectangles,
and later rectangles take precedence in overlaps. A missing or completely
covered named region, unresolved plane separation, insufficient interval
count or exceeded triangle budget raises an error. Projected grid lines
continue beyond finite ribs, so local features can affect distant rows.

Equal triangle counts
---------------------

For this slab the uniform grids coincide with both interfaces.
The table reports absolute effective-index error against the separated
Dirichlet solution (3.1574629348). The graded grids use four growth steps
and a ratio of 1.3. The improvement applies to this example.

==========  =========  ===========  ===========
Shape       Triangles  Uniform      Graded
==========  =========  ===========  ===========
20 by 30    1,200      0.06514345   0.04214265
30 by 45    2,700      0.02828759   0.01959820
40 by 60    4,800      0.01583320   0.01089885
==========  =========  ===========  ===========

For core half-thickness :math:`a`, box width :math:`W`, height :math:`H`
and vacuum wavenumber :math:`k`, matching the even core field and its
derivative to the cladding field gives

.. math::

    u \tan u = v \coth\!\left[v\left(\frac{H}{2a}-1\right)\right],
    \qquad v^2 = (ka)^2(n_\mathrm{core}^2-n_\mathrm{clad}^2)-u^2.

The first root gives
:math:`n_\mathrm{eff}^2=n_\mathrm{core}^2-(u/(ka))^2-(\pi/(kW))^2`.
Reproduce the comparison with
``python -m pytest -q -s tests/test_layer_mesh.py -k slab_mode``.

.. autofunction:: OptiFEM.layer_mesh.layer_mesh
