OptiFEM
========

.. image:: https://raw.githubusercontent.com/MartinPdeS/OptiFEM/HEAD/docs/images/logo-light.svg#gh-light-mode-only
   :alt: OptiFEM logo
   :width: 100%

.. image:: https://raw.githubusercontent.com/MartinPdeS/OptiFEM/HEAD/docs/images/logo-dark.svg#gh-dark-mode-only
   :alt: OptiFEM logo
   :width: 100%

Open-source finite element engine for optics and coupled physics.

|mps-conda| |mps-conda-downloads| |mps-conda-release|

**Licensing.** The engine uses GNU AGPL version 3 only. Separate commercial terms are available by written agreement. Earlier MIT grants remain valid.
See ``LICENSING.md`` and ``LICENSE`` in this checkout.

OptiFEM aims to give researchers an open-source alternative to COMSOL
Multiphysics for building, inspecting and extending their own simulations.

Use the Python API to define fields, assemble weak forms and solve sparse
systems with the C++ core. Applications such as OptiFEM-Studio provide the
user interface separately. The current engine focuses on optical,
thermal, electrical and channel-flow problems. Full COMSOL feature parity and direct
compatibility with COMSOL model files are outside its current scope.

OptiFEM solves scalar waveguide modes with linear or curved quadratic triangles
and 3D diffusion with linear or quadratic tetrahedra.
The C++17 core generates meshes, assembles sparse operators, and solves
diffusion and guided-mode systems using Eigen and Spectra. NumPy is the
only required Python runtime dependency. The build includes both header
libraries and requires no system Eigen or Spectra installation.

Use SI magnitudes throughout. The scalar mode solver assumes weak guidance
and a zero field at the computational boundary. For polarization and loss,
the experimental vector waveguide solver pairs first-, second- or third-order Nédélec elements
with nodal elements. It supports curved triangles, constant-radius bends,
full permittivity tensors, mirror symmetry and rectangular absorbing layers. Check mesh, domain and absorber convergence before
interpreting attenuation.

Compute steady heat conduction, electrostatic fields and DC current in
two or three dimensions. On a shared cross section, transfer Joule heating
to the thermal solver and apply thermo-optic and Pockels shifts to modes.

Use cyclic sectors on fitted fibers and bidirectional eigenmode expansion
for lossless, piecewise uniform guides.

|mps-docs|


Compute the fundamental scalar mode
-----------------------------------

Compute a weak-guidance LP01 mode at 1550 nm with a finite cladding.

.. code-block:: python

   import numpy as np
   import OptiFEM as fem

   wavelength = 1550e-9  # m
   core_radius = 4.1e-6  # m
   cladding_index = 1.444023621703261
   numerical_aperture = 0.14
   core_index = np.hypot(cladding_index, numerical_aperture)
   space = fem.fiber_mesh(core_radius=core_radius, outer_radius=8 * core_radius, resolution=8, order=2)
   radius = np.linalg.norm(space.points, axis=1)
   core = radius[space.cells[:, :3]].max(axis=1) <= core_radius * (1 + 1e-12)

   indices, fields = fem.solve_modes(
       space=space,
       wavelength=wavelength,
       refractive_index=np.where(core, core_index, cladding_index),
   )
   print(f"LP01 effective index = {indices[0]:.9f}")
   print(f"Propagation constant = {2 * np.pi * indices[0] / wavelength:.3e} rad/m")

.. figure:: https://raw.githubusercontent.com/MartinPdeS/OptiFEM/HEAD/docs/source/_static/mode.png

   Fundamental mode intensity at 1550 nm with a mesh overlay. The dashed circle marks the core.

`View the example source <https://github.com/MartinPdeS/OptiFEM/blob/HEAD/examples/fiber.py>`__.

Documentation
-------------

Use the `OptiFEM documentation <https://martinpdes.github.io/OptiFEM/docs/latest/>`__ to work through
examples and look up the inputs and return values of individual functions.

Choose a mesh for the physics
-----------------------------

Use ``OptiFEM.optical_sizing`` to size a common rectangular grid and
check scalar modes across wavelengths. For steady conduction,
``OptiFEM.hybrid`` provides quadrilateral and swept meshes with graded
wall layers and conforming transitions from hexes to prisms.
Use ``OptiFEM.hybrid_quadratic`` to enrich the scalar field.
Save named part and face selections with ``OptiFEM.cad_selections``
when reimporting unchanged STEP geometry. Pass the selections to
``fit_imported_cad`` to recover terminals after assembly remeshing.

Control geometric error on curved interfaces
--------------------------------------------

Use ``OptiFEM.fitted_fiber.fitted_fiber_mesh`` to bound radial error on
the core and exterior of a circular fiber. For separated spherical
inclusions, check both material volume and full surface deviation.

.. code-block:: python

   from OptiFEM.fitted_spheres import fitted_sphere_mesh

   fit = fitted_sphere_mesh(
       size=(1, 1, 1), resolution=1/12,
       spheres={"insert": ((0.46, 0.53, 0.52), 0.24)},
       relative_volume_error=0.001, max_deviation=0.0003,
       max_cells=350_000,
   )
   print(fit.history[-1])

Each pass rechecks the generated geometry. Test physical observables
independently before accepting a solution.

Adapt meshes to optical and thermal fields
------------------------------------------

Track closed scalar annulus resonances in nanometres with
``OptiFEM.ring_adaptation.solve_ring_adaptive``. Transfer absorbed
power between linear simplex grids with ``OptiFEM.absorption.absorption_load``.
Use ``OptiFEM.cad_conduction.solve_cad_conduction`` to measure thermal
resistance between planar ends of a checked bonded assembly.

Use ``OptiFEM.adaptive_fiber.solve_lp01_adaptive`` to check a scalar
step-index mode against a reference and ``OptiFEM.layer_mesh.layer_mesh``
for graded rectangular guides. Extend a section to labelled tetrahedra
with ``OptiFEM.swept_mesh.sweep_section``. For steady heat conduction, use
``OptiFEM.thermal_refinement.refine_thermal`` between solves.
Use ``OptiFEM.probe_refinement.refine_probe`` to measure and limit
the cell chords along a line through a narrow material gap.
For an automatic solve and refinement loop with heat balance,
temperature tolerances and cell and node limits, use
``OptiFEM.adaptive_thermal.solve_thermal_adaptive``.
``OptiFEM.constrained_quality.optimize_constrained`` checks exterior
and material facets before accepting mesh smoothing and flips.

Check imported CAD assemblies
-----------------------------

Inspect narrow faces and short edges with ``OptiFEM.cad_repair.repair_cad``.
Use ``OptiFEM.cad_contacts.classify_contacts`` before specifying bonds
and ``OptiFEM.cad_curved.checked_curved_mesh`` for checked Tet10 geometry.
For graded hexahedral layers use ``OptiFEM.metric_blocks.metric_blocks``.

Inspect STEP and BREP solids with ``OptiFEM.cad_import.checked_import``.
The optional Gmsh workflow checks loose entities and overlaps before
meshing. Give each solid a unique part name and declare intended bonded
interfaces. Set physical tolerances for curved surfaces.

.. code-block:: python

   from OptiFEM.cad_verification import fit_imported_cad

   fit = fit_imported_cad(
       path="sleeve.step", part_names=["sleeve"], spacing=0.45e-3,
       volume_rtol=0.01, face_rtol=0.01, max_deviation=5e-6,
       curvature=12, max_passes=3,
   )
   print(fit.result.parts)

Sampled deviations at triangle centres and edge midpoints do not
bound the error everywhere. Verify the physical solution separately.

Verify a linear mesh before solving
-----------------------------------

Use the independent geometry checks on small linear meshes. Supply the
expected area in square metres or volume in cubic metres. The global
intersection test can be expensive on dense grids.

.. code-block:: python

   from OptiFEM import rectangle_mesh
   from OptiFEM.mesh_checks import validate_mesh, quality_metrics

   grid = rectangle_mesh(size=(2e-6, 1e-6), shape=(8, 4))
   data = dict(points=grid.points, cells=grid.cells)
   print(validate_mesh(**data, expected_measure=2e-12))
   print(quality_metrics(**data)["min_angle_deg"].min())

Persist named planar supports with ``OptiFEM.selections.Selection``.
The meshing guide describes remeshing checks and their limitations.

From hydrodynamic focusing to turbulent mean flow
-------------------------------------------------

Follow 27 particles through a three-inlet flow cell. With sample flow
fixed at 2 nL/s, increasing both sheath flows from 1.5 to 3 nL/s
narrows the simulated detector span from 20.42 to 13.22 µm. Pressure
drop increases from 1.18 to 1.80 Pa on the finest example grid.

.. code-block:: python

   import OptiFEM as fem

   for rate in (1.5e-12, 3e-12):
       run = fem.sheath_study(sample_rate=2e-12, sheath_rates=[rate, rate], level=2)
       print(run["width"] * 1e6, "µm", len(run["events"]["time"]), "crossings")

For smooth parallel walls, ``turbulent_channel`` predicts the steady
mean velocity and wall shear using a Cess closure. See the
`flow examples and validation <https://martinpdes.github.io/OptiFEM/docs/latest/device_design.html#turbulent-mean-flow-between-parallel-walls>`__
for assumptions and comparisons with direct numerical simulations.

Explore photonic bands and thermal feedback
-------------------------------------------

Follow the `coupled photonics guide <https://martinpdes.github.io/OptiFEM/docs/latest/coupled_photonics.html>`__
to compute a stop band, launch a guided mode, measure cavity loss
or feed thermal expansion back into a 3D scattering calculation.

.. figure:: https://raw.githubusercontent.com/MartinPdeS/OptiFEM/HEAD/docs/source/_static/previews/bragg_bands.png
   :alt: Three photonic bands separated by a highlighted stop band

   The two lowest branches of this dielectric stack split by 31.6 THz
   at the zone edge on the example mesh.

The `mode converter <https://martinpdes.github.io/OptiFEM/docs/latest/gallery/2D/mode_converter.html>`__
shows how breaking mirror symmetry transfers power to the second port mode.
The `thermal loop <https://martinpdes.github.io/OptiFEM/docs/latest/gallery/3D/thermal_feedback.html>`__
checks absorbed power against heat extracted at the walls.

Explore electrothermal feedback
-------------------------------

Follow the `resistive neck example <https://martinpdes.github.io/OptiFEM/docs/latest/gallery/2D/self_heating.html>`__
to compare electrical power at fixed voltage, inspect the triangular mesh
and check the heat leaving the pads. For a three-dimensional study, launch
`OptiFEM Studio <https://github.com/MartinPdeS/OptiFEM-Studio>`__ and open
**Self-heating microbridge**.

Import STEP and IGES geometry
-----------------------------

`Explore three CAD imports <https://martinpdes.github.io/OptiFEM/docs/latest/_static/cad/index.html>`__
in synchronized 3D views. Rotate the model and mesh together, then choose
**Cutaway** to inspect the interior tetrahedra.

.. figure:: https://raw.githubusercontent.com/MartinPdeS/OptiFEM/HEAD/docs/source/_static/cad-imports.png
   :alt: STEP assembly, machined component and IGES heat sink beside their tetrahedral meshes.
   :target: https://martinpdes.github.io/OptiFEM/docs/latest/_static/cad/index.html
   :width: 100%

   The left view shows imported surfaces. The right view shows the exposed
   faces of the finite element mesh. The two STEP models come from Gmsh.

* `STEP assembly <https://martinpdes.github.io/OptiFEM/docs/latest/gallery/3D/cad_assembly.html>`__ — preserve 18 solids as separate material regions.
* `Machined component <https://martinpdes.github.io/OptiFEM/docs/latest/gallery/3D/cad_component.html>`__ — check the volume error around a curved bore.
* `IGES heat sink <https://martinpdes.github.io/OptiFEM/docs/latest/gallery/3D/cad_sink.html>`__ — sew imported surfaces and verify the recovered solid.

Install the optional CAD tools with ``python -m pip install "OptiFEM[cad]"``.
For a STEP file in millimetres, set one model unit to 0.001 m.

.. code-block:: python

   import OptiFEM as fem

   with fem.CAD(unit=1e-3) as cad:
       solids = cad.import_step(path="component.step")
       mesh = cad.mesh(regions={"Part": solids}, spacing=1.5, curvature=24)

   print(len(mesh.points), "nodes", len(mesh.cells), "tetrahedra")

Installation
------------

Use CPython 3.12, 3.13 or 3.14 and a C++17 compiler. From this checkout run

.. code-block:: console

   python -m pip install -e .
   python examples/fiber.py
   python examples/waveguide.py
   python examples/curved_fiber.py
   python examples/verified_bend.py
   python examples/slab.py
   python examples/source_scan.py
   python examples/structured_sample.py
   python examples/adaptive_diffusion.py
   python examples/adaptive_fiber.py

Layered samples
---------------

Use ``Sample`` to stack layers and add boxes or spheres in meters.
Its C++ mesher fits tetrahedra to the interfaces without Gmsh.
Index material arrays with ``space.cell_labels`` in ``space.region_names``
order. Use ``space.face_indices(name="z_min")`` to select the entrance
triangles. Refine the grid to check the accuracy of curved surfaces.

Adaptive meshes
---------------

Use ``refine_region``, ``refine_interface`` and ``refine_point`` before
meshing. Set ``transition`` in meters for a gradual change in spacing.
Inspect ``space.quality_report()`` and try ``space.optimized(passes=1)``.
The mesher also accepts cylinders, ellipsoids, rotated boxes, Boolean
combinations, closed STL surfaces and signed distance functions.
For an existing Gmsh model use ``from_gmsh(model=gmsh.model)``.

``DiffusionSolver.solve_adaptive`` and ``solve_mode_adaptive`` use
residual indicators to refine linear elements. Check ``result.converged``
and compare physical observables across initial meshes to assess accuracy.

Repeated illumination
---------------------

Use ``order=2`` for ten-node tetrahedra. ``DiffusionSolver`` reuses
its direct factorization or CG preconditioner. Set ``method="cg"`` with
``preconditioner="jacobi"`` or ``"incomplete_cholesky"``. Pass one source per
column to ``solve`` for a batch of boundary or volume illuminations.
The same instance can be reused while the mesh and materials stay fixed.

Native C++ use
--------------

Link to ``OptiFEM::optifem`` with CMake and include ``optifem.hpp``.
The standalone example in ``tests/native.cpp`` runs both solvers without Python.
See ``CONTRIBUTING.md`` for build instructions.

Sparse operators
----------------

Matrix methods return ``OptiFEM.SparseMatrix``. Use ``@`` for vector and
dense matrix products. Complex coefficients produce complex128 matrices.
Use ``matrix.solve(rhs=loads)`` for sparse LU with one or more nodal loads.
Set ``workers=4`` on matrix methods to enable parallel assembly.
Install the optional ``scipy`` extra and call
``matrix.to_scipy()`` when a SciPy CSR matrix is required.

Validation
----------

The tests check element identities, mesh refinement, energy balance,
the one-dimensional Robin slab solution and the scalar step-index
dispersion equation. With MomentRT and PyFiberModes installed, run
``python validation/compare.py`` for a cross-package comparison.
Run ``python validation/benchmark.py`` for paired timings and a fiber
mesh convergence study.

Documentation and citation
--------------------------

Install the documentation extra with ``python -m pip install -e ".[documentation]"``
and run ``make docs``. Open ``build/docs/index.html`` for model guides,
verification benchmarks and the API reference. The gallery includes
four examples each for 1D slab profiles, 2D fiber modes, 3D light
transport and extra numerical methods.
Cite the version used in your calculations with ``CITATION.cff``.

License
-------

The public engine is offered under **AGPL-3.0-only**. See
``LICENSE`` for the text and ``LICENSING.md`` for separate commercial
licensing, dependency notices and the MIT baseline. Check the terms
shipped with the specific version you use.

Contributing
------------

|mps-ci| |mps-coverage|

For development setup, tests, and pull requests, see the `contributing guide <https://github.com/MartinPdeS/OptiFEM/blob/HEAD/CONTRIBUTING.md>`__.

Contact
-------

For questions, contact Martin Poinsinet de Sivry-Houle.


.. |mps-docs| image:: https://img.shields.io/github/actions/workflow/status/MartinPdeS/OptiFEM/deploy_documentation.yml?style=flat&labelColor=282D35&logoColor=white&label=Docs&logo=readthedocs
   :height: 22px
   :alt: Documentation
   :target: https://martinpdes.github.io/OptiFEM/docs/latest/

.. |mps-ci| image:: https://img.shields.io/github/actions/workflow/status/MartinPdeS/OptiFEM/tests.yml?style=flat&labelColor=282D35&logoColor=white&label=Tests&logo=githubactions
   :height: 22px
   :alt: Tests
   :target: https://github.com/MartinPdeS/OptiFEM/actions/workflows/tests.yml

.. |mps-coverage| image:: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fraw.githubusercontent.com%2FMartinPdeS%2FOptiFEM%2Fpython-coverage-comment-action-data%2Fbadge.svg&query=%28%2F%2F%2A%5Blocal-name%28%29%3D%27text%27%5D%29%5Blast%28%29%5D%2Ftext%28%29&style=flat&labelColor=282D35&logoColor=white&label=Coverage&logo=codecov&color=505E70
   :height: 22px
   :alt: Test coverage
   :target: https://htmlpreview.github.io/?https://github.com/MartinPdeS/OptiFEM/blob/python-coverage-comment-action-data/htmlcov/index.html

.. |mps-conda| image:: https://img.shields.io/conda/vn/martinpdes/optifem?style=flat&labelColor=282D35&logoColor=white&label=Conda&logo=anaconda&color=286A50
   :width: 110px
   :height: 22px
   :alt: Conda version
   :target: https://anaconda.org/martinpdes/optifem

.. |mps-conda-downloads| image:: https://img.shields.io/conda/dn/martinpdes/optifem?style=flat&labelColor=282D35&logoColor=white&label=Total+downloads&logo=simpleanalytics&color=286A50
   :width: 165px
   :height: 22px
   :alt: Total Conda downloads
   :target: https://anaconda.org/martinpdes/optifem

.. |mps-conda-release| image:: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fanaconda.org%2Fmartinpdes%2Foptifem%2Fbadges%2Flatest_release_date.svg&query=%28%2F%2F%2A%5Blocal-name%28%29%3D%27text%27%5D%29%5Blast%28%29%5D%2Ftext%28%29&style=flat&labelColor=282D35&logoColor=white&label=Released&logo=anaconda&color=286A50
   :width: 167px
   :height: 22px
   :alt: Latest Conda release date
   :target: https://anaconda.org/martinpdes/optifem
