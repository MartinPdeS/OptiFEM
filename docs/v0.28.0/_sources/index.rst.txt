OptiFEM
========

OptiFEM is an open-source finite element engine for optics and coupled
physics. Its long-term goal is to provide an open-source alternative to
COMSOL Multiphysics for researchers who want to build, inspect and extend
their own simulations.

Use the Python API to define fields, assemble weak forms and solve sparse
systems with the C++ core. Applications such as OptiFEM-Studio provide the
user interface separately. The current engine focuses on optical,
thermal, electrical and channel-flow problems. Full COMSOL feature parity and direct
compatibility with COMSOL model files are outside its current scope.

For a browser workflow, install ``OptiFEM-Studio`` and open **Self-heating
microbridge**. To see the iteration in Python, explore
:doc:`a resistive neck with temperature feedback <gallery/2D/self_heating>`.
The Studio model uses a 3D substrate and the Python example uses a
2D section cooled at both ends.

For fluid dynamics, :doc:`compare channel models <device_design>`. Trace
particles through a constriction, balance side streams in a 3D flow cell,
or predict wall shear in a fully developed turbulent channel.

Explore :doc:`photonic bands and thermal feedback <coupled_photonics>` or
start with :doc:`getting_started` or :doc:`assemble a coupled weak form <weak_forms>`.

.. toctree::
   :hidden:
   :maxdepth: 2

   Start <getting_started>
   Guide <guide>
   Examples <gallery/index>
   Verification <verification>
   Solver benchmarks <scalability>
   Periodic cells and validation <periodic_cells>
   C++ <native>
   Reference <reference>

Choose a calculation
--------------------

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

The vector solver, octree and extended linear solvers require
OptiFEM 0.4.0 or later. See :doc:`getting_started` for installation.
