Steady diffusion
================

The model solves :math:`-\nabla\cdot(D\nabla u)+\mu_a u=q` with
:math:`D\partial_n u + b u = g` on each exterior facet. Here :math:`q` is the volume source density in W/m³ and defaults to zero. A zero value
for both :math:`b` and :math:`g` gives a reflecting wall. The example uses
the matched-index diffuse source convention of MomentRT, where :math:`g`
is twice the incident irradiance.

.. literalinclude:: ../../examples/slab.py
   :language: python

Multiple illumination spots
---------------------------

By default, ``DiffusionSolver`` reuses one sparse LDLᵀ factorization for fixed diffusion,
absorption and leakage. Source columns are independent. For a large scan,
call ``solve`` on blocks of columns to bound the dense solution memory.
An optional ``volume_source`` adds power density in W/m³ to the right side.
Use ``space.boundary_measures`` to convert a prescribed power to a
facet irradiance. The scan below uses fixed peak irradiance.

.. literalinclude:: ../../examples/source_scan.py
   :language: python


Choose the load
---------------

* Give the diffusion length in meters and absorption in inverse meters,
  either as scalars or one value per tetrahedron.
* Supply boundary flux density in W/m² in ``boundary_facets`` order and
  volume density in W/m³ in ``cells`` order. Each column describes one
  illumination. A scalar or vector load is shared across the batch.
* The returned nodal fluence rate is in W/m². To compare detector powers
  integrate the appropriate outgoing current over the detector area.
  A nodal fluence sample alone cannot give a collected power.

Diffusion assumes that scattering has largely randomized directions.
Treat predictions near a localized source or in a weakly scattering
layer with care. Refinement addresses numerical error within the model.

See :doc:`gallery/1D/slab_balance` and :doc:`gallery/3D/source_scan`.

Choosing a linear solver
------------------------

The default direct solver factors the system once with sparse LDLᵀ.
For larger meshes, try conjugate gradients (CG) with a preconditioner.
The following example solves a 4 mm slab with a spatially quadratic field.

.. code-block:: python

   import numpy as np
   from OptiFEM import DiffusionSolver, box_mesh

   mesh = box_mesh(size=(2e-3, 2e-3, 4e-3), shape=(5, 5, 9), order=2)
   source = np.zeros(len(mesh.boundary_facets))
   source[mesh.face_indices(name="z_min")] = 500  # W/m²
   solver = DiffusionSolver(
       space=mesh, diffusion=1 / 3060, absorption=20, leakage=0.5,
       method="cg", preconditioner="incomplete_cholesky", rtol=1e-10,
   )
   field = solver.solve(boundary_source=source)
   print(solver.iterations, solver.relative_residuals)

* ``"jacobi"`` scales by the inverse diagonal. It is the default for CG.
* ``"incomplete_cholesky"`` builds an approximate sparse factor and applies
  two triangular solves per iteration. Its setup can pay off over many loads.
* ``"none"`` gives an unpreconditioned baseline.

CG checks the Euclidean norm of the recomputed residual divided by the
load norm for each column. A zero load returns zero without iterations.
If the solver reaches ``max_iterations`` without meeting ``rtol``, it raises
``RuntimeError``. This tolerance measures the accuracy of the algebraic
solve. Check spatial error independently by refining the mesh.

Compare :doc:`gallery/extra/preconditioned_diffusion` for iteration counts
and :doc:`gallery/extra/quadratic_tetrahedra` for spatial accuracy.

Modulated illumination
----------------------

With the time convention :math:`e^{+i\\omega t}`, the reaction coefficient
is :math:`\\mu_a + i\\omega/v` in inverse metres, where :math:`v` is the
speed of light in the material. Negative phase indicates a delay.

.. code-block:: python

   reaction = absorption + 2j * np.pi * frequency_hz / speed
   system = space.stiffness(coefficient=diffusion) + space.mass(coefficient=reaction)
   system += space.boundary_mass(coefficient=leakage)
   rhs = space.boundary_mass(coefficient=source) @ np.ones(len(space.points))
   field = system.solve(rhs=rhs)

Here the source is constant on each boundary facet. Multiplication by
the vector of ones integrates the source against the basis functions.
Pass the assembled nodal load to the sparse LU solver. The dedicated
diffusion solver and its conjugate gradient preconditioners require
real coefficients.

See :doc:`gallery/1D/harmonic_diffusion` for the analytical slab solution
and a comparison with the steady solver at zero frequency.
