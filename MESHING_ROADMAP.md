# Meshing engineering record

## Starting point and order of work

Audited OptiFEM e863072, Studio b38a9be and Benchmarks 91add38 with the
Scientific-Mesh and Scientific-CAD sources. OptiFEM pins snapshots in
tools/geometry.json. Changes to those files must originate upstream.
No change to the solver element families or project schema is required for
the first validation work.

1. Save independent measurements on the unmodified solver. Establish real
   geometry, quality and numerical comparisons before performance tuning.
2. Reject invalid connectivity and folded geometry before it reaches a solve.
   Preserve valid mixed winding. Add independent diagnostics for imported
   meshes, physical selections and regression tests across SI scales.
3. Improve constrained generation, fitting and local refinement against
   measured failures. Only then change optimization or parallelism.
4. Integrate the validated measurements with Studio, convergence studies,
   advanced elements and release gates.

## Audit

* cpp/mesh.cpp owns space connectivity, boundary incidence and quadratic
  edge ownership. Two incident cells can occupy the same side of a facet.
  cpp/assembly.cpp checks relative affine determinant magnitude and integrates
  with absolute measure. Quadrature alone can miss a folded curved corner.
* OptiFEM/meshes.py builds structured, inclusion and fitted sample spaces.
  cpp/sample.cpp cuts sign-changing edges, projects and labels by precedence.
  Features inside one cell and multiple crossings need explicit resolution.
  STL edge incidence cannot rule out remote intersections. CAD assembly
  already supports named terminals. Keep its explicit matching rules.
* core/planar.py and cpp/planar.hpp recover constraints and partition by seed.
  Floating-point seed tests use fixed barycentric slack. Review ambiguous
  seeds upstream before changing the pinned snapshot.
* core/tetrahedra.py has topology checks, conservative quadratic determinant
  bounds, explicit repair, extrusion, wall layers and metric adaptation.
  from_tetrahedra enables expensive checks on request. Exchange preserves
  labels and names. Raw cell indices are local to one discretization.
* cpp/adapt.cpp, optimize.cpp and indicators.cpp support conforming splits,
  local quality changes and error indicators. Parent maps cover refinement,
  not independent remeshing. Quality and successive differences alone do
  not bound observable error.
* Studio meshPanel, VolumeMeshingStudy and meshPreview already expose
  quality, presets, resource estimates and refinement alternatives.
  Distinguish the requested mesh from any proposed budget adjustment.
  Review selection identity whenever geometry or a stored project changes.
* validation/mesh_physics.py and validation/interface_quality.py complement
  the separate benchmark repository's engineering studies. Its historical
  profiles use other protocols and are unsuitable as paired baselines.
