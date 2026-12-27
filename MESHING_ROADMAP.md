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

## Foundation delivery

### Completed in this iteration

* Native generation now emits positive connectivity for Cartesian boxes,
  fitted samples and adaptive exports. Mixed orientation in valid supplied
  cells remains supported. Local facet parity detects repeats and neighbors
  on the same side. P2 triangles test the quadratic determinant over the
  full cell using Bernstein coefficients and edge and interior extrema.
* Named sample materials that vanish entirely now stop generation.
  Background may be fully occupied. Boolean membership masks remain
  separate from final label assignments.
* OptiFEM.predicates provides scalar filtered orientation and sphere signs,
  exact barycentric ratios, intersections and closed-shell classification.
  OptiFEM.mesh_checks provides strict linear validation and per-cell quality
  arrays, plus closed-surface checks used on STL import. Explicit winding
  repair returns a separate copy and per-face changes.
* OptiFEM.selections resolves regions, material interfaces, Cartesian faces,
  edges and vertices by physical support. Translated periodic pairs check
  transverse nodes, facets and adjacent labels. Selections survive a JSON
  round trip and changes in node numbering. Partial ports, arbitrary CAD
  faces and non-translational periodic transformations need other rules.
* Studio adds identity checks for fitted solid contacts, per-contact facet
  counts, navigation and quality percentiles in the existing inspectors.
  Changes to raw mesh connectivity can invalidate old mesh-specific picks
  and bisection histories. Review and reselect these on the new mesh.
* The independent meshing-v1 study includes all measurement samples,
  a screening checklist, refinement histories and machine metadata. It
  tests a manufactured screened diffusion field with identical coefficients
  across the interface. It does not test material contrast.

### Numerical evidence

From OptiFEM-Benchmarks/results/meshing-v1, finest background grids,
three solves at each of four resolutions per case, Python 3.12.14,
NumPy 2.5.5, GCC 14.2.0 on Linux x86-64. The baseline was e863072.
Candidate f950ee4 and subsequent 2e7081f had identical recorded scientific
metrics. Flipping the local winding changes the strict orientation result
without changing the physical field to the reported precision.

| Domain | Cells | Nonpositive before | After | Relative nodal RMS before | After |
|---|---:|---:|---:|---:|---:|
| Square | 8,192 | 0 | 0 | 0.0198% | 0.0198% |
| Cube | 10,368 | 5,184 | 0 | 0.6460% | 0.6460% |
| Fitted sphere in cube | 32,989 | 16,499 | 0 | 0.5486% | 0.5486% |

18 of 20 gates passed before, 20 of 20 after. The M03 volume error
oscillated between 1.087% and 1.848% with background spacing because
discrete bisections changed the attained interface grid. At fixed 1/12 m
background spacing, decreasing the interface target from 0.060 to 0.013 m
reduced this error to 0.0685% at 256,572 cells. Minimum mean ratio was
0.1855. The latter is a geometry experiment only.

Strict intersection validation was profiled before and after the projection
filter (4c8e069 → 1bfbb8f). Eight interleaved measurements after two warmups
gave median CPU time 364.78 → 70.15 ms for 2,048 triangles and
2,863.29 → 244.85 ms for 750 tetrahedra. The earlier public engine lacked
this check. Mesh generation itself showed overlapping timing ranges.
No commercial comparison or general speedup is established.

### Reproduce

Use the repository development dependencies in separate environments if
the Ruff versions conflict. Rebuild the extension after C++ changes.
The benchmark repository documents the exact two-checkout timing commands.

~~~sh
python -m pip install -e '.[dev,documentation]'
python -m pytest tests/test_predicates.py tests/test_mesh_checks.py tests/test_selections.py tests/test_sample.py
make native
make check PYTHON=python
make docs PYTHON=python
cd ../OptiFEM-Benchmarks
python -m optifem_benchmarks.meshing --compiler g++ --output build/meshing.json
python -m tools.sphere_convergence > build/sphere-convergence.csv
python -m pytest tests/test_meshing.py
cd ../OptiFEM-Studio
make frontend PYTHON=python
make check PYTHON=python
make browser PYTHON=python
make docs PYTHON=python
~~~

### Remaining validation and implementation

1. **Foundation limits.** The opt-in global scan is for small linear
   verification grids. Candidate pairs can grow quadratically. Test larger
   unstructured meshes before scaling it up. Surface repair changes winding
   only. Extend robust decisions to ambiguous cuts and seed assignment
   upstream. Detect partial feature loss, verify CAD distances, map
   arbitrary ports and add large-model cancellation and recovery checks.
   Recheck supported Python versions, platforms and optional CAD backends.
2. **Generation.** Start with the M03 nonmonotone case. Measure realized
   interface lengths and geometry error separately from field error. Guard
   constraints during planar refinement and examine hard 3D recovery cases
   before selecting a constrained tetrahedralization algorithm. Add narrow
   channels and translated thin-film cases with known analytical volume.
3. **Studio.** Persist a dependency-aware operation tree, support more
   selection types, expose worst-cell navigation and histogram filtering,
   and verify stale results, cancellation and memory estimates on large
   models. Preserve existing study design and execution boundaries.
4. **Adaptivity.** Couple physics sizing to verified observable histories.
   Add mode and scattering reference comparisons with explicit failure
   states, including the unresolved PyMieSim discrepancy.
5. **Element families.** Extend mapped and swept subdivision, anisotropy
   and wall layers. Require full integration and solver validation before
   exposing native quadrilaterals, prisms or hexahedra.
6. **Release readiness.** Test cross-platform scaling, memory ceilings,
   recovery, independent optical and multiphysics cases, published
   comparison reports and licensed COMSOL models when available.
   No claim of production equivalence is supported.

## Verification record

The published [benchmark report](https://github.com/MartinPdeS/OptiFEM-Benchmarks/blob/codex/mesh-study/results/meshing-v1/STATUS.md)
and [protocol](https://github.com/MartinPdeS/OptiFEM-Benchmarks/blob/codex/mesh-study/results/meshing-v1/README.md)
include measurements and reproduction commands. For the supplemental C++
profile, fitting plus labeling the 32,989-cell sphere took a median 2.29 ms
on the baseline and 4.09 ms on the candidate. The measurements ran
sequentially on a shared machine and include scheduling delays. Profiling
used disposable instrumented builds after the original baseline was saved.

| Acceptance item | Evidence and scope |
|---|---|
| Positive orientation | Passed on all 12 M01–M03 levels. Imported valid mixed winding is accepted unless strict positive orientation is requested. |
| Duplicate and nonconforming cells | Native local checks and independent small-mesh tests passed. No global proof for large or curved meshes. |
| Material retention | Entire missing named regions stop sample generation. The thin-film and transfer tests passed. Individual missing components remain possible. |
| Boundary conditions | Named support, contact identity and translated periodic regressions passed. Other assignment types need dedicated validation. |
| Curved Jacobians | Quadratic triangle corner, edge and interior fold tests passed. Use strict Bernstein checks for quadratic tetrahedra. |
| Surface repair | Closed shell and nested cavity tests passed. Repairs are opt-in. Non-manifold inputs require review. |
| Reproducibility | Scientific values identical across all paired candidate rerun rows. Timing and memory varied. |
| Serialization | Engine selection JSON, Studio archives and contact migration covered by tests. Existing mesh-bound picks can require reassignment. |
| Cancellation and recovery | Existing Studio worker tests passed. Cancellation within every native kernel remains open. |
| Quality and accuracy | Finest M03 minimum 0.2025, p5 0.6485 and median 0.8. The 0.1% geometry goal was reached only with extra local refinement. |
| Performance | Validation CPU improvement measured on two grids. No claim for general-generation speed or million-cell scaling. |
| Compatibility | Cloud Linux x86-64, Python 3.12.14. Python 3.13–3.14, other OS/architectures and licensed commercial reference runs untested here. |

## Curved geometry milestone

Existing generation defaults remain in place. Two new opt-in workflows
separate geometry tolerance from field accuracy.

* `OptiFEM.fitted_fiber.fitted_fiber_mesh` selects concentric linear or
  quadratic triangles for two circular interfaces. At the 1 nm target,
  the quadratic LP01 test reduced absolute effective index error from
  1.18e-6 to 7.40e-9 over three resolutions. The reference is the scalar
  step-index dispersion equation. This excludes vector and lossy modes.
* `OptiFEM.fitted_spheres.fitted_sphere_mesh` checks material volumes and
  extrema on the entire planar surface of each separated sphere. A failed
  tolerance triggers local sizing and regeneration. The native
  `Sample.mesh(max_cells=...)` guard limits element counts. Memory, solve
  time and the cost of the previous passes remain separate concerns.
* Studio f8e7c75 reports measured volumes for eligible isolated spheres.
  This inspector does not run the Python tolerance loop or certify the
  solution. Clipping, touching bodies and ambiguous separation can prevent
  a comparison.

The [conductivity study](https://github.com/MartinPdeS/OptiFEM-Benchmarks/tree/codex/mesh-study/results/verified-sphere)
compares both paths on the same engine. Four grids satisfied the 0.1%
volume and 0.3 mm deviation thresholds after three passes. Errors were
nonmonotone with background subdivision. Only the finest fitted grid
reached the 1% field target. Its gradient error fell from 1.583% to 0.846%
at a cost of 32,989 to 256,572 tetrahedra. Reproduce in the benchmark
checkout with `python -m tools.verified_sphere`. Run the engine regressions
with `python -m pytest tests/test_fitted_fiber.py tests/test_fitted_spheres.py`.

### Next comparisons

The [MPHTXT protocol](https://github.com/MartinPdeS/OptiFEM-Benchmarks/blob/codex/mesh-study/COMSOL_MESH.md)
has synthetic parser and solve tests only. Obtain original linear square
and cube exports at three comparable node counts each, with product
version, settings, generation times and peak memory. Verify file handling,
then compare geometry, element quality and common-solver errors. Extend
the protocol to labelled curved inclusions and compare error at matched
degrees of freedom and total cost. No direct COMSOL results are available.
Complex CAD assemblies, thin boundary layers, mixed elements and global
intersection guarantees remain open. Prioritize reducing the regeneration
cost before enabling automatic fitting by default.

### Comparable budget follow-up

Benchmark revision 6b647c9 brackets the fitted result with ordinary
grids at n = 34 and 35. At similar node and tetrahedron counts the
ordinary grids had lower gradient error (0.641% and 0.597%) and higher
fifth percentile quality (0.756 versus 0.452). Their volume errors
exceeded 0.5%. Median generation took 0.636 and 0.316 seconds compared
with 3.333 seconds for fitting, over three runs per setting. Timings
varied on this shared host. Reproduce with `python -m tools.sphere_budget`.
Keep the fit opt-in. Test field-driven background sizing alongside surface
tolerances, and report both errors and total generation cost for each trial.

## Photonics and thermal adaptation milestone

All new paths are opt-in Python modules. Studio retains the preceding
geometry inspector. No new Studio controls or release tags were added.

| Scope | Implementation and evidence | Limits |
|---|---|---|
| Scalar mode convergence | adaptive_fiber.py tracks LP01 by overlap and checks both successive changes and the Bessel solution. At 1,310, 1,550 and 1,650 nm the reference discrepancies were below 9e-9 with 5,952 triangles. | Global remeshing, lossless step-index fiber, normalized frequency from 1 to 4. Small exterior radius negative control correctly withheld convergence. |
| Graded interfaces | layer_mesh.py fixes projected rectangle planes. At 4,800 triangles the slab index error fell from 0.01583 to 0.01090. | Graded along y. No arbitrary curved wall layers. |
| Constrained tetrahedra | swept_mesh.py extends labelled sections through explicit z planes. Cell maps support source transfer. Parallel conduction matched the exact response and a scalar mode mapped to a 1 mW heat load balanced at the walls. | Straight sweeps only. The heat load is prescribed. Check temperature convergence separately. |
| Local refinement | thermal_refinement.py combines volume residuals and interior flux jumps with conforming longest-edge splits. | Linear simplices, isotropic steady conduction, prescribed exterior temperature. Returned count limits do not bound temporary memory. |
| Optimization | constrained_quality.py checks exterior and interface facets, cell counts and quality before accepting smoothing and flips. | Recompute assignments after topology changes. Global intersections are optional. |
| Scaling | S01 generated 1,073,760 tetrahedra in a median 1.94 s with two workers. Worker results were reproducible. | Classification is threaded. Timing ranges overlap. The volume error of 0.2044% misses the stricter 0.1% geometry goal. |

[TH01](https://github.com/MartinPdeS/OptiFEM-Benchmarks/tree/codex/mesh-study/results/thermal-adapt)
measured 33.79% versus 15.61% relative gradient error at a 24,576-cell
ceiling. The optimized run took 2.234 s versus 0.039 s for uniform.
This localized source is a different problem from the conducting sphere.
[S01](https://github.com/MartinPdeS/OptiFEM-Benchmarks/tree/codex/mesh-study/results/scale-mesh)
records all 27 scaling runs. Neither study includes a commercial solver.

Next, measure temperature convergence and optical feedback on the swept
guide, transfer sources conservatively across topology changes and reduce
the repeated solve cost. Extend wall grading to curved devices and test
constraint recovery on non-sweepable CAD assemblies. Profile serial
topology work before adding parallel kernels. Bring successful controls
to Studio with cancellation and assignment migration. Direct commercial
validation still needs genuine exported reference meshes and timings.

## Budget planning, automatic conduction and graded optical projects

### Verified behavior

* cpp/adapt.cpp predicts the cost of each ranked prefix using shared
  midpoint ownership and the extra cut on the edge opposite a tetrahedron's
  first split. Tests compare predicted limits against actual subdivisions
  at every node and cell threshold on six planar and spatial grids.
  The C++ extension must be rebuilt. Budgets cover child mesh counts.
  Scratch arrays, sparse matrices and process memory require separate limits.
* In [TH02](https://github.com/MartinPdeS/OptiFEM-Benchmarks/tree/codex/mesh-study/results/refinement-cost),
  the largest adaptive run used 13 builds instead of 39. Identical final
  geometry and gradient error were observed in all paired draws. Median
  time dropped from 6.623 s to 1.764 s on that grid. Concurrent builds
  caused high timing variability. This change targets redundant work
  and leaves the finest relative gradient error at 15.89%.
* adaptive_thermal.py automates linear steady conduction with fixed wall
  temperatures. Monitor changes in the mean or peak, residual reduction,
  power balance and optional reference error. The cube test reduced mean
  temperature error from 0.05556 to 0.00314 K. A stopping test does not
  provide a certified error bound. Cell data transfer inherits constant
  loads. Re-evaluate varying sources in a custom loop.
* probe_refinement.py limits chord lengths in a named region along a
  fully covered line. [CG02](https://github.com/MartinPdeS/OptiFEM-Benchmarks/tree/codex/mesh-study/results/cad-gap)
  verified nine probes between curved CAD spheres. Local splits added
  19 tetrahedra and reduced the largest sampled chord from 44.293 nm
  to 33.166 nm. Minimum mean ratio fell from 0.35486 to 0.35481.
  The nominal gap is 100 nm. Its faceted axial width stayed 100.890 nm.
* Studio f86cf1b adds saved horizontal grading for compatible rectangular
  optical models. The builder shares one implementation across preview,
  solves and refinement. Existing projects keep their previous path.
  Browser checks cover the saved Directional coupler, solving and switching
  back to adaptive meshing. The thermal loop and probe workflow are Python APIs.

### Remaining work

Use independent temperature and waveguide observables when choosing
grading. Add surface-wide gap checks and geometry projection to complement
line measurements. Benchmark mixed boundary conditions, higher-order
mappings and non-sweepable industrial CAD on independent models. Compare
wall time on dedicated hardware. No licensed COMSOL measurements were
available for this milestone. The commercial comparison protocol is still
pending validation on original exports.

## CAD robustness milestone

The checked workflow is opt-in. The original CAD.mesh overlap precedence
and default Studio project paths are unchanged. Rebuild the engine and
install the optional CAD extra. No pinned upstream snapshots were edited.

* cad_import.py validates STEP/STP and BREP solid closure, loose entities,
  edge incidence and overlaps. Optional sewing requires unique geometric
  matches and intact part, face and edge measurements. It is conservative
  and does not reconstruct open shells.
* cad_verification.py checks part volumes, CAD face triangulations and
  declared material bonds. In baseline linear meshes, edge contact shared
  five nodes, a corner shared one and a nominal 1e-8 model-unit gap became
  a 31-node bond. The strict path rejects all three when no bond is
  declared. A four-way face-linked junction and exact two-block current
  checks passed. Components receive distinct names.
* Geometric misses can trigger fresh imports at doubled curvature settings.
  The 0.1 mm sleeve had 0.2494% volume error at 406 tetrahedra and still
  deviated by 32.946 µm at a sampled point. After two retries the maximum
  sampled deviation was 2.916 µm at 3,070 tetrahedra. DC power error was
  0.2499%. Volume error increased on the intermediate pass.
* Studio b4344a5 inspects a trusted STEP file in a time-limited subprocess.
  It leaves the active project untouched. It does not import editable CAD,
  transfer physics or apply geometry repair.
* [Exchange and contact studies](https://github.com/MartinPdeS/OptiFEM-Benchmarks/tree/codex/mesh-study/results/cad-import)
  cover 18 baseline and six automatically checked DC solves. All 120
  transformed block decisions matched expectations. These examples use
  OpenCASCADE on both sides. They are not independent vendor qualification.

Next, replay unmodified vendor assemblies with reference dimensions and
known connectivity. Track persistent part and face identities across
revisions, check both sides of trimmed surfaces and test thin walls at
multiple locations. Extend to non-manifold diagnostics, high-order CAD
validation and bounded-memory generation. Direct commercial comparison
remains open. The sampled error metric does not guarantee a maximum over
every point, and the post-generation element limit cannot bound Gmsh's
peak memory. No general CAD reliability score is inferred.

## Integrated meshing milestone

This section supersedes earlier limitations where indicated. Engine
features remain opt-in except for the tetrahedral storage change, rounded
pole recognition and the microring winding correction.

### What changed

* cpp/mesh.cpp groups linear 3D facets by their least vertex and checks
  both orientation and multiplicity before allocating element caches.
  cpp/sample.cpp releases temporary arrays and passes through the worker
  count. Output numbering and boundary ordering remain deterministic.
* OptiFEM/cad_selections.py binds named geometric signatures across
  reimports and persists them as JSON. It rejects ambiguous, absent or
  changed parts and faces. Identical physical swaps and moved components
  need external identity information. Rebinding requires unchanged geometry
  at its original location.
* OptiFEM/cad_import.py distinguishes rounded singular poles on spheres
  and cones from open edges using incidence, coincident vertex tags,
  analytic face type and residual length. OptiFEM/cad_verification.py adds
  measured curvature retries and optional local sizes on planar faces
  with curved trims. Local face fields currently require a single solid.
* OptiFEM/hybrid.py builds Cartesian and annular quads, graded sweeps,
  hexes, pyramids, tetrahedra and prisms with compatible interfaces.
  The dedicated solver handles steady scalar diffusion with isotropic
  cell coefficients. CPU quadrature feeds the existing sparse solver.
  General imported hybrid cells, high order and vector electromagnetics
  need separate spaces, integration rules and validation.
* OptiFEM/optical_sizing.py sizes rectangular guides across wavelengths
  and checks successive fundamental scalar mode solutions, separation
  and overlap. Lossy indices support planning only. The slab example
  used 950, 3,800 and 15,200 triangles. The finest absolute effective
  index errors were below 0.00008 at 1310 and 1550 nm.
  examples/coupled_optothermal.py transfers prescribed absorbed power
  to thermal quads conservatively and estimates a one-way index shift.
* Studio c45d61b adds checked, editable axis-aligned STEP boxes. The
  assembly reader verifies solids, stepBoxes.ts checks the entire
  import and its meshed volumes, and Assembly.tsx exposes materials.
  Unsupported shapes remain inspection-only. The solved two-box example
  retained 1.2 and 0.75 µm³ over four grids. Peak temperature changed
  from 379.343 K at 14,688 tetrahedra to 382.788 K at 338,688.
  This is a refinement observation with no certified continuum limit.

### Measurements in OptiFEM-Benchmarks

| Fitted sphere cells | Median old s | Median new s | Old peak B/cell | New peak B/cell |
|---:|---:|---:|---:|---:|
|1,073,760|2.363|0.996|401.8|251.4|
|5,200,372|11.499|3.916|373.2|229.8|
|10,202,351|17.719|7.141|373.5|222.3|

S02 compares three fresh generation processes per build and size, two
workers, process peak RSS through generation. Every size had identical
point, cell and material digests across builds and no nonpositive volumes.
The million-cell timings reached 1.32 s and all three memory samples
exceeded 250 B/cell. The 10M timings were below 8 s. Assembly, solve and
independent audit time are outside these generation measurements.

The mixed cube test reduced maximum nodal error from 0.00850 K to
0.00055 K. Annulus conductance error fell from 1.588% to 0.098%.
PM01–PM06 covered six reduced photonics problems and seven observables.
All improved over three levels and met their thresholds. The original
microring generated reversed raw tetrahedra. After correction all 18
solved grids had positive raw orientation and the resonance shifts held.

External STEP study on all 28 FreeCAD IDF files in Debian freecad-common
1.0.0+dfsg-8+deb13u3 improved preflight from 21 to 25 accepted. Two
exports lacked solids and one included a loose surface. Nine of 23
single solids passed the initial grid, 22 passed with measured retries.
The capacitor hit the 90 s timeout. A separate local trim run resolved
it. The two disconnected assemblies used explicit no-bond models.
All 25 accepted inputs reached an electrical patch solve with maximum
power error 0.389% across the main, assembly and trim runs. Some meshes
contain very low mean ratios. Passing a linear field test does not qualify
these cells for stress or electromagnetic calculations.

### Reproduce

Install the engine with its CAD extra and the repository development
tools. Run make native, make check, make docs and
`python examples/coupled_optothermal.py` from the engine. In Studio
run make frontend, make check, make browser and make docs with Chromium
and the same engine. In Benchmarks use make check and the procedures in
results/scale-large, results/hybrid, results/photonics-mesh and
results/external-step. Source STEP files remain in the FreeCAD package.
Use COMSOL_MESH.md for paired MPHTXT measurements when licensed output
becomes available.

### Remaining work in priority order

1. Set physics-specific quality thresholds and exercise local sliver
   correction while preserving curved boundaries, features and tags.
   Add a held-out corpus of supplier assemblies with independent drawings,
   contact intent and topology revisions. Measure rejection reasons and
   false acceptances separately. A 99% CAD rate remains unestablished.
2. Extend Studio beyond boxes using an immutable CAD source and verified
   material and boundary mappings through edits. Implement trimmed edge
   target transfer across fragmentation with explicit ambiguity handling.
3. Validate coupled error estimators and vector mode tracking around
   crossings, lossy materials and open boundaries. Establish automatic
   convergence rates on unseen inputs. A 95% rate remains unestablished.
4. Qualify swept high-order and vector elements, CAD boundary layers
   with collision handling, and mixed-cell transfer and display in Studio.
5. Profile full solve memory and throughput on multiple platforms and
   real GPU devices. Current measurements are CPU only. Obtain matched
   commercial reference studies before making any parity claim.

## Local quality repair follow-up

OptiFEM/cad_verification.py adds an opt-in single-solid quality retry.
Supply repair_quality=True, a strictly positive minimum_ratio and an
explicit total pass limit to fit_imported_cad. Each failed quality check
records the count and up to 16 local size fields in SI units. The next
mesh uses the original STEP or BREP snapshot with the accumulated fields.
Geometry, topology, size and shape checks still apply. The previous
immediate rejection behavior remains the default. Exhaustion raises
FitRejected with a location and history. The size cap still applies
after generation, so bound worker memory for untrusted workloads.

The four poorest measured FreeCAD fits had 145 tetrahedra below a
diagnostic mean ratio of 0.01. The opt-in workflow remeshed all four
within three passes and left zero below that floor. Total cells rose
from 106,785 to 149,247. The minimum mean ratio across the four final
meshes was 0.01204. Linear voltage and power checks passed. Integrated
quadratic voltage error improved on two parts and rose 0.46% and 1.69%
on the other two. A physics error estimator is still necessary.

Run tests/test_cad_verification.py and the paired procedure in the
benchmark repository at results/quality-repair/README.md. The new
tools/quality_repair.py reproduces the selected inputs and evaluates
the full squared error with exact simplex moments. Next, combine local
quality checks with a user-selected observable tolerance, extend the
fields to bonded assemblies with verified feature identities, and
validate on unseen supplier drawings before assigning reliability scores.

## Assembly and quadratic field milestone

Scientific-CAD 9c2198a provides a post-fragment sizing callback in
scientific_cad/model.py. The engine includes the matching pinned source.
It computes local trim targets on final surfaces and combines them with
gap, region and quality fields. OptiFEM/cad_verification.py also rebinds
saved JSON part and exterior boundary signatures on every fitted import.
Previously the fit path required names in file order and limited local
fields to a single solid. The final interface still has to match the
declared contact pairs. Split or interior terminals fail closed.

A reordered 1 µm foil bonded to a 200 µm pad retained 1 mm² contact and
9.90099 mW power after one quality retry. In a separate partial circular
bond test the contact area error decreased from 2.5505% to 0.5069%.
The minimum mean ratio went from 0.207 to 0.139. Refinement of a thin
bond can also exhaust the pass budget. Qualify shape and physical output
independently. See results/assembly-order in OptiFEM-Benchmarks.

OptiFEM/hybrid_quadratic.py enriches the mapped scalar diffusion field
with shared nodes for Quad9, Hex27, Prism18, Tet10 and Pyramid14.
Pyramids use rational functions. On 12 radial intervals and 48 sectors,
annular conductance error went from 0.17435% to 0.00743%, with 624 and
2,400 field nodes respectively. Geometry remains polygonal. The method
does not extend vector wave spaces or arbitrary imported mixed meshes.
The backend study in results/hybrid-backends verified linear mixed
diffusion on CPU in three precision profiles. CUDA and Metal remain
unmeasured and the quadratic path is currently CPU double precision.

Studio 04143bc adds a separate checked STEP mesh workflow in Assembly.tsx,
StepMesh.tsx, server.py and assembly.py. It accepts bonded curved solids,
supports rotation and inspection, and exports tetrahedra in SI units
with physical names. The structured editor still accepts only recognized
boxes as editable STEP solids. Material properties and boundary conditions
must be supplied separately for an exported mesh. The flange example
was reopened and solved outside Studio. Thermal resistance was 678124,
676392 and 675779 K/W on 6,488, 15,976 and 34,474 tetrahedra using
demonstration material constants and a 10 K imposed temperature difference.

Reproduce with make check and make docs in the engine, Scientific-CAD
and Studio, make frontend and the STEP browser tests in Studio, and
python -m tools.assembly_order plus make check in Benchmarks.
Next priorities are solver-ready CAD projects in Studio with durable
material and terminal bindings, curved higher-order mixed geometry,
held-out assemblies from independent suppliers and matched GPU and
commercial runs. No commercial score follows from these examples.

## Physical convergence and external CAD

The checked assembly workflow now solves steady heat flow in Studio. Load a
trusted STEP assembly, specify bonds and isotropic conductivities and use
opposite planar ends. For a fitted mesh the Python entry point is
`OptiFEM.cad_conduction.solve_cad_conduction`. Reject components that miss
a terminal or connect only at an edge or vertex. Studio reimports the STEP
file and checks geometry at each level. Using the material library values
401 and 1.38 W/(m K) on the drilled flange gives 687946, 686799 and 686082
K/W at 6488, 10816 and 19486 tetrahedra. The earlier series used 400 and
1.4 W/(m K). Compare like inputs. Reconstructing gradients and boundary
reactions from the exported tetrahedra and temperatures reproduced the
final resistance. Two small changes in resistance measure stability only.

The scalar Dirichlet annulus solver uses a quadratic radial basis, checks
mode overlap and spectral separation and stops on successive wavelength
changes. Of 144 test cases, 142 met the 0.01 nm target on the initial run.
Both unresolved cases needed a finer starting grid. No accepted wavelength
missed the independent Bessel reference tolerance. The model omits open
boundaries, coupling and vector effects.

The absorption transfer conserves total power and first moments for
piecewise linear fields on nonmatching simplex meshes. Check peak and
local temperatures separately. See the Benchmarks results directory
`physics-goals` for the manufactured heat solutions and resonance matrix.

### Priority for the next qualification run

1. Preserve all IC01 outcomes. Seven of 31 component files passed through
   the patch solve in 20 seconds. Separate invalid inputs from supported
   solid models by independent inspection before estimating a success rate.
   Never assume contact intent. Measure time by phase on Top and the pump
   cover before selecting new sizing limits.
2. Keep the 33-point B-spline pole check tied to its own edge. Extend tests
   for trimmed seams and independently bound surface deviation. Reject
   unclear topology. Track the low quality tail on every recovered case.
3. Verify open vector resonances, contact resistance and curved high-order
   elements against independent references. Continue collecting distinct
   industrial models and paired solver runs. Commercial parity, GPU timing,
   memory below 200 bytes per tetrahedron and 99% CAD reliability remain
   unverified.

## Industrial qualification on 1,000 STEP files

See the [IC02 primary results](https://github.com/MartinPdeS/OptiFEM-Benchmarks/blob/codex/cad-meshing-integration/results/kicad-step/README.md)
and [recovery audit](https://github.com/MartinPdeS/OptiFEM-Benchmarks/blob/codex/cad-meshing-integration/results/cad-integration/README.md).
The seam guard rejected ten unorientable imports. One assembly overlapped.
All 989 remaining files matched the reference counts and volumes on recheck.
The two readers share OCCT and the sample includes related variants from one
electronics library. The guard was developed on this sample.

The pinned primary engine passed geometry and DC checks on 855/989 eligible
inputs under a 15 second cap. Exceeding 99% needs 980 passes. Retries with
different time and resolution budgets are reported separately. A guarded
collapse of two short trims on a flat-top LED raised its minimum mean ratio
from 0.00000972 to 0.2696 while retaining 16 faces. This repair is opt-in.

1. Address the 25 through-hole capacitor and 18 varistor fit misses. Forty
   through-hole capacitors passed with minimum ratio below 0.01. Measure
   the effect of feature constraints on the worst elements, and preserve
   the original volume, individual face area and distance tolerances.
2. Profile the 23 TO/SOT and 13 inductor timeouts in isolation. Keep worker
   crashes and timeouts in the primary denominator. Freeze one recovery
   policy and a common time budget before testing on unseen assemblies.
3. Extend the axis-aligned graded hex sweep to curved block interfaces
   with Jacobian bounds. Check nonlocal intersections and bound distances
   on trimmed curved patches before claiming global validity. Evaluate
   assembly contacts on a second kernel and independent product families.

## Profile resolution and curved sweeps

The [recovery study](https://github.com/MartinPdeS/OptiFEM-Benchmarks/blob/codex/cad-meshing-integration/results/profile-trials/README.md)
accounts for 51 additional eligible IC02 models. A total of 980/989
(99.09%) have at least one passing mesh with a minimum mean ratio of
0.01 across mixed settings and budgets. Five quality interventions use
guarded short-edge repairs. Preserve the 855/989 primary score separately.
The 47 original low-quality successes required 1,269,534 cells in the
selected alternatives, up from 924,200. Study cost and accuracy together.

Four potentiometers with overlapping mesh facets, three crystal packages
with problematic periodic surface meshing, one LED with inconsistent
boundary triangulation and one inductor with point or edge contact remain.
Do not infer an electrical bond from geometric adjacency. The independent
IC03 mechanical study was substantially harder, with 4/14 primary passes.

Curved block sweeps now support open station paths with common transverse
topology. Strict linear CAD checks provide conditional one-sided distance
bounds and force nonlocal intersection checks. Neither feature certifies
general high-order meshes. The next comparison needs a fixed total budget,
one frozen policy, unseen product families and declared interface intent.

## Gap audit after profile recovery

| Capability reviewed | Existing implementation | Work in this cycle | Open limitation |
|---|---|---|---|
| Unstructured anisotropy | Scientific-Mesh already supports piecewise constant tensor refinement in TetrahedralMesh.adapt | adapt_field samples both incident materials on each round. OptiFEM.spatial_metric adds Hessian sizing, field transfer and parent-volume checks | Refinement only. A sampled Hessian can miss interior variation. |
| Boundary layers | wall_layers and metric_blocks provide normal offsets and graded blocks | OptiFEM.prism_layers checks prism orientation, stack collisions and triangle obstacles | Uniform layer count. No automatic corner termination or local shortening. |
| Curved hex geometry | curved_blocks sweeps a common lattice along station planes | Verified existing scope and left the algorithm unchanged | General CAD block decomposition and closed sweeps remain open. |
| CAD repair and verification | OptiFEM.cad_repair and cad_verification support guarded repairs and strict one-sided bounds | Studio exposes numerical sizing and strict verification with persistent controls | Per-face Python callbacks, automatic quality repair, mesh adaptation and prism extrusion remain engine-only. |
| Production reliability | IC02 used several retrospective trials | IC04 freezes one policy before fitting 24 new files. 15/21 admitted models passed | Four timeouts and two assembly failures. Neither assembly passed. |
| Cost and accuracy | Existing generation studies measure a fitted sphere | Paired unstructured tensor refinement and a harmonic conduction comparison | CPU measurements on a shared host. No licensed commercial solver run. |

The geometry kernel snapshot in OptiFEM now pins Scientific-Mesh 3619d02.
Scientific-CAD remains unchanged. The separate [mechanical holdout](https://github.com/MartinPdeS/OptiFEM-Benchmarks/blob/codex/cad-meshing-integration/results/mechanical-holdout/README.md)
and [scaling and field study](https://github.com/MartinPdeS/OptiFEM-Benchmarks/blob/codex/cad-meshing-integration/results/mesh-scaling/README.md)
record the workload, exclusions and raw outcomes. Freeze fresh inputs for
any future qualification. Use current failures for development only.
