Checking spacing across a narrow gap
====================================

A requested mesh size can leave longer segments inside individual
elements. Supply a fully covered segment in metres and the name of
the material to refine. The segment may cross other materials.

.. code-block:: python

   from OptiFEM import Sample
   from OptiFEM.probe_refinement import refine_probe

   part = Sample(size=(1e-6, 1e-6, 1e-6))
   part.add_layer(name="skin", thickness=0.25e-6)
   mesh = part.mesh(resolution=0.25e-6)
   fit = refine_probe(
       mesh=mesh, start=(0.43e-6, 0.31e-6, 0),
       end=(0.43e-6, 0.31e-6, 1e-6), region="skin",
       max_chord=7e-8, max_cells=100000, max_nodes=50000,
   )
   print(fit.status, fit.maxima)
   if fit.status != "satisfied":
       raise RuntimeError("Probe tolerance unmet")
   original_labels = mesh.cell_labels[fit.parent_cells]

The code clips the segment against barycentric half-spaces of candidate
linear triangles or tetrahedra. Both neighbors can contribute on a shared
facet. Segment coverage uses a relative floating-point tolerance of
1e-10. Supply a conforming, nonoverlapping mesh. Check unfamiliar inputs
with :doc:`mesh_checks` before using this measurement.

The largest measured chords drive conforming longest-edge bisection.
A pass can leave the maximum unchanged. The default of 12 measurement
passes includes the first mesh. A returned status of budget_reached or
pass_limit means the requested length has not been achieved. Use
fit.parent_cells for data on the initial cells. Intermediate parent
maps cover only one refinement.

This method preserves planar facets. It cannot repair the original
geometric error or guarantee a size away from the segment. Use several
probes and measure the solution separately. The CG02 benchmark in
OptiFEM-Benchmarks includes nine parallel probes through a curved CAD gap.
