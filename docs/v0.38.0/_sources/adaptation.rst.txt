Adaptive optical solves
=======================

Adaptive solves use linear elements. For a final quadratic diffusion solve,
enrich ``result.space`` with ``.quadratic()`` and use the material and load
arrays for that final mesh. The CG solver settings carry over between
linear refinement steps. Each mesh receives a new preconditioner.

The estimator combines piecewise volume residuals, interior normal flux
jumps and, for diffusion, the Robin boundary residual. It normalizes by
diffusion energy or the mode gradient norm. Cells are ranked by squared
indicator until the requested fraction is reached. The estimate guides
refinement and does not guarantee a particular error in fluence or
effective index. Inspect the final convergence flag and repeat with
a finer initial geometry. The source and material data remain piecewise
constant under subdivision.

.. literalinclude:: ../../examples/adaptive_diffusion.py
   :language: python

.. literalinclude:: ../../examples/adaptive_fiber.py
   :language: python
