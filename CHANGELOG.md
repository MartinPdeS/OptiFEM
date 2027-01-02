# Changelog

## [Unreleased]

## [0.39.9] - 2027-01-02

- Integrate pressure and viscous forces on curved tetrahedral walls for aerodynamic loads and transfer to matching structural meshes.

## [0.39.8] - 2027-01-02

- Map tetrahedral fields onto regular 3D lattices with native cell lookup and barycentric weights.

## [0.39.7] - 2026-12-31

- Add sparse LDLᵀ factorization and component-wise stiffness assembly for static linear tetrahedral solids.

## [0.39.6] - 2026-12-31

## [0.39.5] - 2026-12-31

- Couple guided optical modes to heat, mechanical deformation and scalar transport. Track mode overlap and power transfer between meshes in steady and transient studies.

## [0.39.4] - 2026-12-31

- Add coupled device and energy models, machine dynamics, impact and structural response calculations.
- Support fixed-step transient k–ω SST in rectangular flow volumes with prescribed wall and inlet turbulence conditions.
- Propagate optical pulses with third- and fourth-order dispersion and adaptive step doubling. Calculate spectral energy density and pump depletion in second-harmonic generation.

## [0.39.3] - 2026-12-29

- Stream true relative residuals from Schwarz solves through an optional callback, including recycled columns and zero loads.

## [0.39.2] - 2026-12-29

- Solve finite-strain solids with linear or quadratic tetrahedra, adaptive load increments and pseudo-arclength continuation. Record Newton residuals, damping and peak displacement along the load path.
- Use SciPy for Schwarz-preconditioned GMRES with a linear coarse space for quadratic displacement fields, or monitor the smallest constrained tangent stiffness eigenvalue at each equilibrium.
- Compute traction jumps across interior faces to guide local mesh refinement.

## [0.39.1] - 2026-12-29

- Add open and lossy Maxwell ports, reciprocal and adjoint modes, adaptive eigenmode expansion and hollow-core fiber loss checks.
- Add reusable sparse solver plans, binary result storage, field comparisons and observable sensitivities.
- Extend physical unit checks and verify public result fields and the HDF5 layout.

## [0.39.0] - 2026-12-28

- Add transient flow step doubling, enclosed natural convection, prestressed beam frequencies and filtered elastic and thermal compliance design with directional derivative checks.

- Solve full-vector scattering between multiple planar apertures selected by boundary facet IDs. Each port has its own transverse frame and propagating mode count.
- Drive tetrahedral flows with a moving lid or inlet and outlet, and report volume fluxes. Compute clamp and rigid stop reactions for finite-strain traction tests.

## [0.38.0] - 2026-12-28

- Solve electroquasistatic AC conduction with dielectric heating. Transfer pressure and viscous shear from a fluid wall to a matching elastic solid with thermal strain.
- Add cellwise Brinkman resistance to incompressible flow, plus volume forces and nodal forces in static elasticity.

## [0.37.0] - 2026-12-28

- Add WALE for transient 3D flow, developed turbulent channel heat transfer and wall shear diagnostics.
- Evaluate latent heat secants, phase-dependent conductivity and exponential relaxation.

- Reuse Schwarz factors and solution directions for related loads and avoid redundant local residual evaluations.
- Add matrix-free Newton–Krylov feedback and per-field convergence tolerances to coupled systems.
- Measure CAD clearances, size opposing faces locally and refine labelled tetrahedral interfaces with field transfer.

## [0.36.0] - 2026-12-28

- Add two-level Schwarz CG to steady transport and constrained solves, differentiate connected steady physics across meshes and support filtered material designs with prescribed volume.

- Audit assembly contacts and toroidal seams, repair bounded defects, retry failed generation, verify curved tetrahedra and grade hexahedral blocks from directional metrics.

- Check collapsed B-spline trims, solve planar-terminal assembly conduction, transfer optical heating and track closed scalar annulus resonances.

- Rebind named terminals during STEP assembly fitting, combine local sizing with gap controls and solve quadratic mixed-cell diffusion.

- Retry low-quality single-solid tetrahedral meshes with local sizing and report rejected cell locations.

- Rebind named CAD selections, plan multi-wavelength optical grids and solve steady scalar diffusion on mixed swept cells.
- Reduce tetrahedral boundary storage and correct raw microring winding.

- Verify STEP and BREP solids, declared assembly contacts, mesh boundaries and per-face geometry. Retry imports that miss curved geometry tolerances.
- Check and refine measured material chords along straight probes in planar and volume meshes.
- Plan conforming thermal splits under cell and node budgets and automate steady thermal convergence checks.
- Add adaptive scalar fiber solves, graded waveguide layers, labelled tetrahedral sweeps, conduction residual refinement and constraint checks for mesh optimization.
- Add tolerance-driven meshing for circular fibers and separated spheres, plus an optional native tetrahedron budget for samples.

- Check simplex winding, shared facets, quadratic triangle folds and STL intersections.
- Add scalar geometric predicates, independent linear mesh checks, shape metrics and named physical selections.

## [0.35.0] - 2026-12-26

- Accept per-wavelength port power targets with independent gradients and checkpoint recovery.
- Add wall layers with explicit first spacing, a coupled interferometer arm, a weak-guidance taper and independent scalar reference solvers in `OptiFEM.engineering`.
- Extend the focused-flow study with a fourth grid and add a million-element electrothermal benchmark.
- Connect physics blocks with unit checks, replay CAD assignments after edits and verify multiple observables against individual tolerances.
- Add `material_response` for scalar transport and linear elasticity with cellwise sensitivities, fixed loads and independent linear observations. Check against centered differences and exact coefficient scaling.
- Add `plan_scattering_solver` to select flexible GMRES for first-order scattering systems with 4,096 to 15,999 free unknowns. Keep LU fallback in automatic mode below 16,000.

## [0.34.0] - 2026-12-26

- Add ModeTracker for optical sweeps with warm starts, wider searches and recovery at intermediate wavelengths.
- Track branches through larger candidate sets and retain accepted samples on unresolved spectral intervals.
- Screen suspect modes and estimate mesh corrections for effective indices and polarization splitting.

## [0.33.0] - 2026-12-26

- Add cubic vector modes and curved interfaces. Reject ambiguous three-cell permittivity.
- Report iteration failures through ConvergenceError and plan slender TEM solves before assembly.
- Verify public function return types, add the typing marker and extend geometry and capacity regressions.

## [0.32.0] - 2026-12-26

- Fit elliptical inclusions with constrained triangulation and expose a flux metric for adaptive refinement.
- Update the Scientific-Mesh snapshot and add physical validation cases for fitted interfaces.

## [0.31.0] - 2026-12-26

- Add optional quality passes to planar waveguide meshes. Smooth interior nodes and swap triangle diagonals while retaining material edges.
- Protect end planes and wall layers during tetrahedral optimization. Improve circular footprint fitting and recover curvature on isolated cylinder walls.
- Add a reproducible comparison of interface accuracy, poor elements and meshing time in validation/interface_quality.py.

## [0.30.0] - 2026-12-26

- Solve thermal and electrical contact resistance and bonded or frictionless mechanical interfaces on conforming tetrahedral assemblies.
- Return tracked propagation constants from port sweeps and improve exposed-face detection on bored terminals.
- Support finer cylinder wake grids with up to 20 lattice intervals across the obstacle.

## [0.29.0] - 2026-12-26

- Add nonlinear reaction systems, coupled device analysis, assembly editing and optical particle detection.
- Extend turbulence transport, multiphase flow, particle forcing and flexible-wall coupling.
- Add MPI checkpoints, mesh warm starts, memory-aware sweeps and 100 manufactured verification cases.

## [0.28.0] - 2026-12-26

- Expose existing solvers through thermal, electrostatics, fluidics, electromagnetics and photonics modules.
- Isolate incident polarization setup and verify transverse and circular polarization conventions.

## [0.27.0] - 2026-12-25

- Simulate time-resolved planar channel wakes with obstacles, velocity, pressure and vorticity snapshots.
- Report failed wake limits with measured values and suggested changes to the recording window, grid or flow model.

## [0.26.0] - 2026-12-25

- Solve coherent port networks and verify power, residuals and grid convergence.

## [0.25.1] - 2026-12-25

- Compare STEP and IGES imports with their tetrahedral meshes in three interactive gallery examples.

## [0.25.0] - 2026-12-25

- Solve layered boxes, refine marked tetrahedra, check curved CAD elements and import IGES solids.
- Add Anderson coupling, streamline stabilization, RMS port optimization and early stopping for vector verification.
- Track accuracy, memory and runtime for silicon and layered conduction on release tags.

## [0.24.0] - 2026-12-25

- Support selective interval bisection with physical refinement seeds in Waveguide.mesh.

- Add eight engineering studies, a time-resolved planar wake model and prescribed-node verification.

## [0.23.0] - 2026-12-25

- Add a fully developed turbulent plane-channel mean profile using the Cess closure, with two DNS bulk-speed checks.

- Reduce repeated level-set reductions during fitted triangle meshing and verify circle-area convergence.

- Add graded channel extrusion, 3D sheath focusing, Stokes drag, Brownian motion, detector events and pressure-constrained design. Reduce flow assembly memory and publish refinement and timing checks.

- Add open-channel and implicit transient laminar flow, passive heat and dye transport and planar particle tracking.

- Add periodic Yee pulses, rigid acoustic resonances, adaptive scattering enrichment, particle stress forces and small-deformation optical feedback. Include a perforated busbar benchmark, measured tube comparison and five laboratory studies.

- Add independent scattering checks, polarimetry, a broadband retarder study, CAD feature replay and conservative coupled density transfer.
- Add sensor-based stopping, reusable Maxwell connectivity, batched circuit networks, robust Pareto selection and plane-wave force and axial torque integration.

- Add complex port convergence checks, memory-limited Krylov bases, port-only sweeps, automatic clearance sizing, topology checks and add-drop ring spectra.

## [0.22.1] - 2026-12-24

- Add a separable box solver, goal-driven refinement and coupled scheduling with unit checks.
- Support coherent ports, fill-constrained robust design and PackLab sphere transfer.
- Share CAD and tetrahedral mesh sources with Scientific-CAD and Scientific-Mesh.

## [0.22.0] - 2026-12-24

- Separate sparse operators, array validation, vector mode analysis and dispersion from space construction and Maxwell solves.

- Add bounded worst-case inverse design, adjoint and scalar shape gradients, assembly interference checks and STEP export.

- Add full-vector 3D periodic bands, auxiliary-space Maxwell GMRES and offline validation reports.

## [0.21.0] - 2026-12-24

- Add thirteen interactive Python examples for the digital laboratory and scalable solver workflows.

- Add native edge numbering, element-by-element Maxwell GMRES, parallel frequency sweeps and incremental Whitney integration for moving meshes.
- Reuse multigrid cycles with updated scalar operators, distribute partitioned CG through optional MPI and resume parallel numeric sweeps from disk.
- Add reproducible solver time, peak RSS and device benchmarks.

- Add eight reproducible digital laboratory studies with reference checks and resolution histories.

- Refine narrow gaps between spherical regions locally, including tilted pairs.
- Import ten-node Gmsh tetrahedra and generate quadratic CAD meshes with shared curved material interfaces.

## [0.20.0] - 2026-12-24

- Add optional CAD construction, STEP import and fitted region meshes through Gmsh.
- Solve tetrahedral Maxwell resonances, periodic cells, waveguide ports and driven sources. Add single-mode pulse propagation and planar port design.
- Model heated rings, phase change, thermal contacts, laminar flow and finite strain. Add reusable overlapping subdomain solves.
- Add four executable device studies and 100 analytical comparisons across ten families.

## [0.19.0] - 2026-12-24

- Connect real and complex responses on different meshes, track convergence and adapt time steps. Add steady 3D photothermal and strain feedback.
- Add planar cavity frequencies, material Q, Bloch bands, driven guided ports, modal network connections, Drude–Lorentz dispersion and polarization radiation patterns.
- Add twelve executable examples and optional optical package comparisons.
- Add directional feature sizing, graded wall layers and curved quadratic tetrahedra.
- Parallelize single-load element products and add matrix-free constrained scalar and elasticity solves, geometric multigrid and lower block preconditioning.
- Reuse steady operators and allow disk-backed TEM sweep fields.

## [0.18.0] - 2026-12-24

- Add small-strain elasticity and thermal expansion on tetrahedral meshes.
- Add acoustic pressure, magnetostatics, duct flow and carrier transport models.
- Extend mesh refinement and design optimization, with new field benchmarks and thermal layout examples.

## [0.17.1] - 2026-12-24

- Run installed-wheel examples in UTF-8 mode so Windows can print numerical reports on Python 3.12–3.14.
- Pass the PYPI_API_TOKEN repository secret to the release workflow.

## [0.17.0] - 2026-12-24

- Fit curved section interfaces with shared edge root searches and optimize tetrahedra while preserving overlapping material masks.
- Reuse factors for repeated steady loads and warm-start electrothermal CG iterations. Select algebraic multigrid automatically on large CPU systems.

## [0.16.0] - 2026-12-23

- Control projected grid spacing by shape name in Waveguide.mesh and optionally limit triangle counts before grid allocation.
- Solve real assembled systems with damped Newton iterations, backward Euler or Crank–Nicolson. Inspect residuals and reactions at each step.
- Preserve unequal field widths in block Jacobi after eliminating constraints. Follow two diffusing heat pulses in the gallery.

## [0.15.1] - 2026-12-23

- Compare fixed and temperature-dependent resistivity in a microbridge, inspect the mesh and check heat balance in the new Python gallery example.

## [0.15.0] - 2026-12-22

- Solve self-consistent DC conduction and Joule heating with temperature-dependent resistivity and inspect the iteration history.
- Report absorption cross sections per tetrahedron for coupling 3D scattering to thermal simulations.
- Refine projected waveguide features and evaluate ten reduced device models for interactive studies.

## [0.14.0] - 2026-12-22

- Assemble coupled nodal weak forms with scalar and vector fields, integrate domain and boundary loads, and reuse sparse solvers with prescribed values or complex phase ties.

## [0.13.1] - 2026-12-22

- Solve 3D Maxwell port and scattering systems with native sparse LU, GMRES or flexible GMRES without SciPy. Inspect true residuals at restarts and reuse element blocks in TEM wavelength sweeps.
- Add interactive finite-element grids to all 44 gallery examples, with node overlays for triangles and cutaway views for tetrahedra.
- Explore optical vortices, intensity transfer between waveguides, ring heating, film spectra, polarized scattering and Maxwell solver convergence in six new examples.

## [0.13.0] - 2026-12-22

- Add parallel right-hand sides and optional Metal and CUDA backends for conjugate gradient solves, with mixed-precision refinement.
- Removed the embedded browser application, its command and the GUI extra. Install OptiFEM-Studio separately and use `optifem_studio.builder.calculate` for saved projects.

## [0.12.0] - 2026-12-17

- Plan scattering solves from available RAM and fitted degrees of freedom. Show time estimates and adjustable per-job budgets in Studio.
- Assemble 3D Maxwell elements in parallel C++ and solve larger systems with vertex-patch preconditioned GMRES.
- Size scattering meshes from wavelength and curvature, reconstruct field slices by material and check cross sections across three meshes.

## [0.11.0] - 2026-12-17

- Solve free-space scattering with six-sided PML, adjustable plane-wave polarization and first- or second-order Nédélec elements.
- Inspect incident, scattered and total fields, export angular scattering data and compare cross sections with a Mie sphere reference.
- Add broadside cylinder and absorbing sphere examples alongside the guided TEM fixture.
- Organize the 2D and 3D editors around six workspaces with one contextual model panel.
- Add a Three.js solid editor, shared 3D materials, fitted electrical and thermal contacts, study series and saved-solution comparisons.
- Fit 3D Studio tetrahedra to solid boundaries, control spacing per solid, inspect mesh quality and probe fields on the fitted mesh.
- Add 3D Studio for editing solids and solving electrostatic, conductive, thermal and Joule heating problems on tetrahedral meshes.
- Add a driven 3D Maxwell solver for a two-port TEM fixture with an optional output PML. The GUI extra now includes SciPy.
- Inspect volumetric results with slices, clipping, isosurfaces and streamlines. Export fields and extrude existing drawings.
- Add 24 editable Studio examples with computed field previews and a New filter for photonics, fiber, thermal, electrical and coupled experiments.

## [0.10.0] - 2026-12-16

- Redesign the local browser Studio with project tabs, a resizable workspace and a searchable library of twelve examples.
- Draw and combine regions, configure electrical, thermal and optical studies, and inspect mesh and field data.
- Run cancellable studies and parameter sweeps, compare line profiles and export results as CSV.
- Bundle the React interface with the Python package. Update the GUI dependencies with `python -m pip install --upgrade "OptiFEM[gui]"` to use the FastAPI server.

## [0.9.0] - 2026-12-16

- Solve steady heat conduction, electrostatics and DC current with mixed boundaries on triangles and tetrahedra.
- Couple Joule heating, thermo-optic index shifts and Pockels tensors to vector modes on a shared mesh.
- Add heated and electro-optic strip presets, field maps and six executable multiphysics examples.

## [0.8.0] - 2026-12-16

- Add the optional Plotly Dash mode studio, local field probes and CSV export.
- Solve cyclic phase classes and fitted fiber mirror sectors.
- Cascade lossless propagating modes with bidirectional eigenmode expansion and add twelve executable gallery studies.

- Add full complex permittivity tensors and electric and magnetic mirror boundaries for vector modes.
- Recycle eigenvectors in sequential wavelength and bend sweeps and compute tracked design sensitivities.
- Search absorbing layer widths and strengths with mesh, domain and loss stability checks.

## [0.7.0] - 2026-12-16

- Add mode diameters, divergence estimates, regional power and confinement fractions, Gaussian launch overlap, scalar Kerr coefficients, pair lengths and wavelength dispersion derivatives.
- Parallelize Maxwell element integration and deterministic sparse reduction with an independent assembly worker setting.

- Support quadratic curved triangle geometry for vector modes and constant-radius bends with quadrature-dependent material tensors.
- Add optical fiber and integrated guide templates, radius sweeps and empirical mesh, order, domain and absorber checks.
- Track branches by maximum total overlap and report confidence for mode groups and changing meshes.
- Evaluate rectangular absorber stretches at integration points for both straight and bent guides.

## [0.6.0] - 2026-12-16

- Add centered waveguide geometry, optical dispersion models, parallel parameter sweeps and convergence reports.
- Move Maxwell assembly and field reconstruction into a reusable C++ plan and add optional restarted Arnoldi iteration.
- Explore mode components, axial flux and polarization in interactive Plotly figures.

## [0.5.0] - 2026-12-16

- Add second-order Nédélec waveguide elements and independent absorbing layer widths along each axis.
- Integrate vector power using element quadrature and add power normalization, effective area, modal projections, attenuation and group index.
- Validate polarization splitting and slab leakage and document accuracy, runtime and memory against PyFiberModes.

## [0.4.0] - 2026-12-16

- Add reusable sparse assembly plans, LDLT refactorization, warm starts, aggregation multigrid, GMRES, BiCGSTAB and block Jacobi.
- Pack symmetric element matrices, support matrix-free products and parallelize geometry and grid evaluation.
- Add directional layer spacing, sphere chord targets, octree refinement and coarsening, optional Delaunay meshes and detector-weighted adaptation.
- Add linear simplex forms and experimental mixed vector modes with diagonal materials, rectangular absorbing layers, wavelength tracking and dispersion.
- Expand modeling guides, numerical checks, interactive examples and the dark theme logo.

## [0.3.1] - 2026-12-16

- Build Windows Conda packages with Visual Studio 2022 for Python 3.12 through 3.14.

## [0.3.0] - 2026-12-15

- Assemble real and complex sparse matrices from coordinate entries and square grids of blocks.
- Reuse owned sparse LU factors across vector and batched solves with `SparseMatrix.factorize()`.

## [0.2.0] - 2026-12-15

- Add ten-node tetrahedra with quadratic spatial fields and six-node boundary faces.
- Add conjugate gradients with Jacobi or incomplete Cholesky preconditioning for diffusion.
- Assemble complex mass, boundary mass and stiffness matrices and solve real or complex systems with sparse LU.
- Support deterministic parallel matrix assembly in operator, diffusion and mode APIs.

## [0.1.0] - In development

- Solve steady optical diffusion on labeled tetrahedral meshes.
- Compute scalar fiber modes with linear or curved quadratic triangles.
- Refine meshes by region, interface, source position or residual indicator.
- Provide C++17 and Python interfaces with executable scientific examples.

[Unreleased]: https://github.com/MartinPdeS/OptiFEM/compare/v0.39.9...HEAD
[0.39.9]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.39.9
[0.39.8]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.39.8
[0.39.7]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.39.7
[0.39.6]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.39.6
[0.39.5]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.39.5
[0.39.4]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.39.4
[0.39.3]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.39.3
[0.39.2]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.39.2
[0.39.1]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.39.1
[0.39.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.39.0
[0.38.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.38.0
[0.37.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.37.0
[0.36.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.36.0
[0.35.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.35.0
[0.34.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.34.0
[0.33.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.33.0
[0.32.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.32.0
[0.31.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.31.0
[0.30.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.30.0
[0.29.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.29.0
[0.28.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.28.0
[0.27.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.27.0
[0.26.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.26.0
[0.25.1]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.25.1
[0.25.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.25.0
[0.24.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.24.0
[0.23.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.23.0
[0.22.1]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.22.1
[0.22.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.22.0
[0.21.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.21.0
[0.20.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.20.0
[0.19.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.19.0
[0.18.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.18.0
[0.17.1]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.17.1
[0.17.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.17.0
[0.16.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.16.0
[0.15.1]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.15.1
[0.15.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.15.0
[0.14.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.14.0
[0.13.1]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.13.1
[0.13.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.13.0
[0.12.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.12.0
[0.11.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.11.0
[0.10.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.10.0
[0.9.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.9.0
[0.8.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.8.0
[0.7.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.7.0
[0.6.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.6.0
[0.5.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.5.0
[0.4.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.4.0
[0.3.1]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.3.1
[0.3.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.3.0
[0.2.0]: https://github.com/MartinPdeS/OptiFEM/releases/tag/v0.2.0
[0.1.0]: https://github.com/MartinPdeS/OptiFEM/blob/master/CHANGELOG.md
