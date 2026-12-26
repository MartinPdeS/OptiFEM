OptiFEM
========

.. toctree::
   :hidden:
   :maxdepth: 2

   User guide <guide>
   Examples <gallery/index>
   API <reference>
   Developers <developers>

Choose a calculation
--------------------

For a first calculation, :doc:`install OptiFEM <getting_started>` and
:doc:`solve a fiber mode <modes>`. The example starts with a core radius and
wavelength and returns a dimensionless effective index and a propagation
constant in radians per meter.

.. raw:: html

   <nav class="calculation-grid" aria-label="Modeling guides">
     <a href="modes.html"><small>01 · Scalar modes</small><strong>Find a fiber mode</strong>Compute the effective index and confinement of a step-index fiber.</a>
     <a href="vector.html"><small>02 · Vector modes</small><strong>Resolve polarization</strong>Inspect all six field components and track a branch across wavelengths.</a>
     <a href="diffusion.html"><small>03 · Diffusion</small><strong>Model a source scan</strong>Predict fluence in tissue and check the power balance.</a>
     <a href="resolution.html"><small>04 · Mesh design</small><strong>Resolve a thin layer</strong>Choose depth spacing, local refinement or an octree.</a>
     <a href="systems.html"><small>05 · Linear systems</small><strong>Reuse a calculation</strong>Match the solver to the matrix and decide what to cache.</a>
     <a href="verification.html"><small>06 · Verification</small><strong>Check your result</strong>Compare a computed observable with an independent reference.</a>
     <a href="sectors.html"><small>07 · Symmetry</small><strong>Choose a phase class</strong>Reduce a circular fiber to a repeating sector.</a>
     <a href="eme.html"><small>08 · Propagation</small><strong>Build a cavity</strong>Match modes across discontinuities and compute transmission.</a>
     <a href="multiphysics.html"><small>09 · Multiphysics</small><strong>Apply heat and voltage</strong>Compute temperature, bias fields and optical mode shifts.</a>
     <a href="maxwell_3d.html"><small>10 · 3D Maxwell</small><strong>Explore scattering and transmission</strong>Rotate a radiation pattern and sweep a dielectric film.</a>
   </nav>

From a field to a defensible result
-----------------------------------

#. **Choose an observable.** For a waveguide, track the effective index of
   one mode. For a heater, record the peak temperature and its location.
#. **Change one numerical choice.** :doc:`Refine the mesh <adaptation>`
   with all physical inputs fixed. Then vary the outer boundary separately.
#. **Check independently.** Use :doc:`analytical references <verification>`
   and :doc:`solver benchmarks <scalability>` to separate accuracy from cost.

Prefer a visual workflow?
-------------------------

Use `OptiFEM Studio <https://martinpdes.github.io/OptiFEM-Studio/docs/latest/>`__
to draw a model, inspect the mesh and compare runs in a browser. For example,
compare **Self-heating microbridge** with the
:doc:`Python resistive neck <gallery/2D/self_heating>`. The Studio example
includes a 3D substrate. The Python model cools a 2D section at both ends,
so the temperatures describe different thermal paths.

OptiFEM aims to offer an open-source alternative to COMSOL Multiphysics
for optics and coupled physics. It uses its own models and cannot read
COMSOL project files.
