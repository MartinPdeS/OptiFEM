Multiphysics Studio
===================

Install the optional graphical interface from the checkout and launch it
with the same interpreter.

.. code-block:: console

   python -m pip install -e ".[gui]"
   OptiFEM

If port 8050 is busy, run ``OptiFEM --port 8051`` and use the new port
in the browser. The module command ``python -m OptiFEM.studio`` also works.

Open ``http://127.0.0.1:8050`` on the same machine. The server runs
locally until you stop it with Ctrl+C. Leave the loopback binding in
place. The app is designed for a single researcher.

Solve a three-dimensional volume
--------------------------------

Choose **3D Studio** on the home screen or go directly to
``http://127.0.0.1:8050/?volume``. The three spatial coordinates are
independent. The separate **3D surface** option in the cross-section
editor uses height to display a scalar.

The six workspaces share a resizable panel. **Geometry** edits
the model, **Materials** assigns physical properties, **Physics** defines
the equations and contacts, **Mesh** controls resolution, **Study**
configures runs and **Results** displays solved fields. The project
icon and active controls follow the physics of the model or the
selected solution. Field palettes and material colors are independent
of these interface accents.

#. Open **Examples** to browse the 3D gallery. Filter by physics or
   search for a model or field. Escape closes the gallery without
   changing the model. Selecting a card replaces the current project
   and clears its saved results. Choose **Buried heat source** and select the heater
   in the viewport or tree. **Move**, **Scale** and **Rotate Z** offer
   handles. Rotation applies to boxes and polygon extrusions. Enter
   lengths in µm, or type an expression such as 850 nm or 1 µm / 2.
   Press Escape to return to selection. Shift-click a second layer in
   the tree to combine it with the first.
#. Select **Domain** for the three sizes and background assignment.
   **Add** inserts a box, sphere, cylinder parallel to z or polygon
   extrusion. Enter extrusion vertices in perimeter order as x,y pairs
   relative to the center, normalized by the full width and height.
   Both coordinates must lie between −0.5 and 0.5. Union, subtraction
   and intersection modify the preceding layer. Later layers override
   earlier ones. Hiding an object only affects the design viewport.
#. In **Geometry**, choose a project material for the selected layer or
   background. The grey fields show the properties used by the current
   physics. Choose **Custom values** to edit a local copy. This freezes
   a dispersive index at the current wavelength. For Maxwell, choosing
   an optical model creates a project material with the other properties
   copied from the selection.
#. In **Materials**, edit the selected material and check the regions
   that should share it. Uncheck an assignment to make an independent
   copy. The optical model supplies only the real index at the chosen
   wavelength. Check the loss, electrical and thermal properties
   separately. The volumetric heat source stays with its region.
#. In **Physics**, select the active terminal, ground or heat sink.
   Click a domain plane, or choose **Outer mesh** or a material
   under **Pick on** to select fitted triangles. **Coplanar** includes
   every matching triangle on that plane in the chosen region. Use
   **Triangle** for individual facets and Shift-click to toggle them.
   A fixed potential or temperature applies to all vertices on each
   selected face, including shared vertices. Conflicting values are
   rejected. Reselect fitted patches after a mesh change. Full-wave
   ports remain on the two z planes.
#. In **Mesh**, use a preset or enter a target spacing. Expand
   **Advanced intervals** for per-axis control. For example, 16
   intervals across 4 µm give a base spacing of 0.25 µm. Set a solid's
   local spacing to 0.14 µm to concentrate refinement around it.
   Zero restores automatic sizing. Studio shows the automatic target
   beside each refined region. Presets and target spacing changes
   scale explicit local sizes by the cube root of the ratio of old to
   new base cell counts. Advanced per-axis edits keep explicit sizes
   fixed. Tetrahedral diagonals can be longer
   than the target spacing. If the mesh exceeds the solver limit, click
   **Fit mesh to budget**. Studio tests coarser settings and applies the
   first mesh that fits. The TEM fixture keeps the z intervals and PML depth.
   Review the intervals and local spacing before solving. Undo restores
   the previous settings. A mesh that fits still needs a convergence check.
#. In **Mesh**, **Full mesh** shows the triangulated domain boundary
   and fitted solid surfaces. Choose **Solids** to hide the background
   or **Section** to move a plane through the interior tetrahedra.
   **Quality** and **Cell size** color exposed faces by their owning
   tetrahedra. **Below 0.1** isolates poor elements. Box faces
   and extrusion caps align with mesh planes. The mesher splits shared
   edges at curved and polygonal sides, which are piecewise planar.
   Small features and sharp corners can be missed. Refine and compare
   the integrated material volume and the quantity of interest.
   **Mesh quality** bins the physical tetrahedra by mean ratio, from
   zero (degenerate) to one (regular). The aspect ratio is the longest
   edge divided by the shortest altitude, scaled to one for a regular
   tetrahedron. Inspect low-quality cells when changing spacing.
   **Solids** shows the design radii of isolated spheres and cylinders.
   Intersecting solids and Boolean groups retain their meshed boundaries.
#. Select **Solve**. Rotate the scene by dragging. **Slice** samples
   a coordinate plane. **Clip** keeps the portion below the plane.
   **Isosurface** selects a field level. **Volume** renders a range of
   values. For **Streamlines**, choose a vector quantity and move the
   seed plane. Rotate so that the paths are visible.
#. In **Results**, select the field beneath the viewport. Open
   **Plot settings** on the plot toolbar for color limits, sampling
   and overlays. The available controls follow the current view.
   Press Escape to close the panel. Solution metrics, probes,
   comparisons and integrals stay in the results sidebar.
#. For derived fields such as current density, open **Plot settings**
   and select **Sampling** in **Slice**, **Clip** or **Surface**. **By material** averages incident
   cell samples by volume separately for each region at a vertex.
   **Raw elements** uses the owning tetrahedron's sample without
   smoothing. Both use fitted faces in Surface. **Smooth across all**
   uses a single nodal average across interfaces. The displayed limits,
   probes and profiles follow this choice. At an interface a point
   probe can fall on either side. Move slightly into the material to
   sample a specific side. **Subtract** compares nodal averages.
#. **Save** downloads version 3 inputs. **Open** restores them.
   **Export fields** writes JSON with inputs, nodes in µm, zero-based
   tetrahedra, material labels, volumes in µm³, quality, fields and metrics. For derived fields
   use ``cellValues`` for centroid samples. Exported ``values`` are volume-weighted
   averages over incident tetrahedra and can smooth discontinuities. Streamlines
   follow interpolated vectors in both directions. The renderer needs
   WebGL 2.

Use **Configurations** in **Study** to keep named input snapshots in this tab.
**Study** also supports a sequential parameter sweep, a three-level base
mesh comparison, a two-point sensitivity slope and a Maxwell output PML
sweep. Sweep inputs must satisfy the mesh and material limits.

For example, open **Perforated bridge**, choose **Fine** in **Mesh**,
then **Study → Mesh convergence** and **Run study**. The three levels
use 60%, 80% and 100% of the current intervals, rounded to integers,
with scaled local spacing. With a TEM output PML the z grid stays fixed
to preserve absorber thickness. In **Results**, compare Joule power
and peak current density using the **Mesh convergence** selector.
The chart groups distinct meshes with matching model inputs, including
manual runs, by physical tetrahedron count. Peaks use maximum absolute
cell samples or nodal values for primary fields, independent of display
smoothing. Change is the absolute difference divided by the magnitude
of the preceding value, expressed as a percentage. A zero denominator
gives an absolute difference instead. The changes measure sensitivity
to the mesh and do not bound the error. Inspect peaks and integral
quantities separately.

**Results** retains up to eight solutions in the open 3D session. Opening
a different project or reloading the browser clears them. Editing a
model preserves its solved snapshots. **Restore** copies a snapshot's
inputs back to the editor. Choose **Compare with** for side-by-side
plots of matching quantities on equal domains, or **Subtract** for
the difference on the selected solution's nodes. The reference field
is interpolated onto those nodes. **Export fields** writes the original
selected solution. Hover and click two field points or enter precise coordinates under **Probe coordinates** for a line profile. The volume
integral uses cell samples when available. Surface integrals use nodal
values over the region's entire fitted boundary.

To reuse a drawing, choose **Extrude in 3D** in the 2D command palette
or open a version 2 file in 3D Studio. The transfer copies the current
geometry and scalar properties. Ellipses become 32-sided polygons.
Recheck the study, boundaries, thicknesses and resolution after transfer.
Parameter bindings, tensors, mode settings and coupled optical responses
do not carry over. Optical drawings become finite scatterers occupying
half of the z extent. Wide devices can excite modes beyond the TEM model.

Inspect a dielectric sphere
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Choose **Dielectric sphere** and click **Solve**. **Surface** shows the
interpolated voltage on the sphere and electric field lines through
the surrounding volume. Click a field point to inspect its coordinates
and value. Switch from potential to electric field to examine the poles.
For potential, probes and slices interpolate nodal values inside the containing tetrahedron.
Volume and isosurface plots resample this field on a regular display grid. Derived quantities can be smoothed across material jumps.

**Plot settings → Surface range** fits the colors to the sampled boundary of an isolated
curved solid. Turn it off to compare with the full domain. The inspector
always shows domain extrema. **Slice** overlays the circular intersection
of the design sphere and the selected plane. **Mesh** shows the actual
element boundaries used by the solver.

Use X, Y or Z to view along an axis. The orbit button restores the
isometric view. The camera button exports a PNG with the current
view, quantity and units. Toggle the model panel or use the expand button to focus on the scene.

Static volume studies
^^^^^^^^^^^^^^^^^^^^^

**Dielectric sphere** solves electrostatics. **Conducting via** solves
DC conduction. The selected negative-axis face is biased relative to
the grounded opposite face. Other faces are insulated. **Perforated
bridge** transfers Joule heat into a steady thermal solve on the same
mesh. The sink face has prescribed temperature and other faces are
adiabatic. The background fills the bore, so check its conductivity.
The GUI accepts up to 24 solids, 12,000 base grid cells and 100,000
fitted tetrahedra for static models.

Free-space scattering
^^^^^^^^^^^^^^^^^^^^^

Open **Examples → Broadside cylinder** and choose **Solve**. The incident
wave travels along +x across a finite z-directed cylinder. The first
plot shows the scattered electric amplitude on the central xy plane.
The white curve marks the design boundary. **Scattering post** uses a
guided wave along +z and has different boundary conditions.

In **Physics**, set the vacuum wavelength in µm and the three angles in
degrees. Azimuth rotates from +x toward +y. Elevation tilts toward +z.
At zero polarization angle, E lies in the xy plane perpendicular to the
azimuth direction. Positive rotation follows the right-hand rule about
propagation. Ellipticity χ ranges from −45° to +45°. Zero gives
linear polarization and the endpoints give circular polarization.
The incident phasor is cos(χ) e + i sin(χ) (d × e), where d is the
propagation direction and e is the reference polarization.
The orange and cyan arrows show propagation and polarization.
Choose a real background index and leave background on all sides of
each body. Materials use the complex index n + iκ with κ ≥ 0.

The time convention is exp(−iωt). The solver drives the scattered
electric field with the permittivity contrast times the incident
plane wave (1 V/m). A quadratic Cartesian PML stretches all six sides
of the box and terminates at a perfect electric conductor. Only the
physical volume appears in field plots. Switch between incident,
scattered and total amplitudes, or select the real component projected
onto the incident polarization to see wavefronts. The incident amplitude
is spatially constant.

**Far field** plots the differential scattering cross section on a linear
radial scale in the incident E and H planes. For elliptical polarization the cuts follow the reference
polarization and its perpendicular. Zero scattering angle is forward.
The angular CSV contains the three Cartesian components of the observation
unit vector, differential area in µm²/sr and quadrature weight in sr.
Sum the products of the last two columns to recover scattering in µm².
The near-to-far calculation integrates the induced polarization currents
over the scatterer. Absorption comes from the dissipated power integral
and extinction from the forward optical theorem. Energy mismatch compares
extinction with scattering plus absorption relative to the larger magnitude.

For **Mie sphere**, the radius is 0.2 µm, wavelength 1 µm and index
1.2 + 0.01i in vacuum. The independent spherical partial-wave series
in ``tests/test_scattering.py`` gives scattering 0.00882163 µm²,
absorption 0.00456512 µm² and extinction 0.01338674 µm². See also
`Mie efficiencies <https://miepython.readthedocs.io/en/latest/02_efficiencies.html>`_.
Compare the three areas as you refine. Small energy mismatch alone
cannot establish accuracy. Increase the background clearance and PML
layers separately to check reflections. Each layer has the base spacing
of its axis, so changing the grid also changes absorber thickness.

Choose **Mesh → Fine** for eight base intervals per host wavelength.
The other first-order presets use five and 6.5. The grid follows changes
to wavelength, host index and domain size. **Target spacing** or
per-axis edits switch to manual intervals. For curved objects use zero
local spacing to apply both curvature and material wavelength limits.
Explicit local targets override automatic local sizing.

Choose **Study → Mesh convergence** and run the series. Studio checks
both successive changes in scattering, absorption and extinction on
the three finest distinct meshes and the final energy mismatch.
The 3% threshold is a screening criterion. A passing result says
nothing about local field convergence or sensitivity to boundary
placement. For the broadside cylinder the Fine preset targets a
0.12 µm base spacing and 0.06 µm local spacing.

**Quadratic · by material** reconstructs scattered and total electric
magnitudes on slices. For lowest-order elements, weighted affine
fits to centroid phasors on each vertex patch provide vertex and
edge-midpoint estimates. For enriched elements the solver evaluates
the basis at the ten sites and averages traces within each material.
The quadratic interpolation also applies to slice probes. **Raw elements**
shows the original centroid magnitudes. Reconstruction only affects
visualization. Cross sections use quadrature on the solved field.

**Physics → Linear solver** chooses sparse LU or restarted GMRES.
Automatic selection uses GMRES from 10,000 free unknowns, with
overlapping vertex patches. A small imaginary shift stabilizes each
patch inverse. The residual uses the original system, and an unconverged
solve raises an error. Automatic mode can retry with LU below 16,000
unknowns. Both 3D
Maxwell solvers assemble local matrices with up to four CPU threads
in Studio. In Python set the workers argument explicitly for parallel
assembly.

For scattering, **Mesh** and **Study** show the fitted tetrahedron count
including PML, exact free degrees of freedom, projected worker memory
and approximate time per solve. The footer counts the displayed physical
mesh only. Time estimates use CPU measurements on sphere meshes and
depend on the machine, material contrast, solver and convergence.
Results show elapsed computation time and, where available, worker
peak memory. Browser memory and retained results are separate.

Open **Resource limits** to set the share of available RAM per job
(40% by default, adjustable from 5% to 80%). The optional time budget
rejects estimates above the chosen number of minutes. Zero disables
the time check. Both settings are saved with the project. Studio
samples available RAM again for every job. The GUI extra uses psutil.
Without it, the standalone builder assumes 2 GiB before applying the
selected share. Allow extra headroom for concurrent jobs.

The mesher checks a lower bound before allocation, then limits refinement
based on available memory. After fitting, Studio estimates assembly,
Krylov storage or LU fill using the actual free unknown count.
These are planning estimates, not hard operating-system limits.
**Fit mesh to budget** tries coarser meshes against the same settings.
It does not launch a solve. Check resolution again before interpreting
a fitted result.

**Local second order** enriches the edges and faces of contrast cells
with shared tangential functions. Its presets use three, four
and five base intervals per host wavelength. Large sparse factorizations can be slow. The Python
API also supports global second order with ``order=2``. Use meters for
mesh coordinates, wavelength and shell depths. The mesh includes the
absorber. Increase ``angular_order`` to check far-field integration.

.. code-block:: python

   import numpy as np
   from OptiFEM import box_mesh, solve_scattering_3d

   mesh = box_mesh(size=[2e-6] * 3, shape=[9] * 3)
   centers = mesh.points[mesh.cells].mean(axis=1)
   cube = np.max(abs(centers - 1e-6), axis=1) < 0.25e-6
   result = solve_scattering_3d(
       mesh=mesh,
       wavelength=1.5e-6,
       permittivity=np.where(cube, 1.1**2, 1.0),
       pml_depth=0.5e-6,
       direction=[1, 1, 1],
       polarization=[1, -1, 0],
       order=2,
       local_order=True,
   )
   print("Scattering (µm²)", result.scattering * 1e12)
   print("Extinction (µm²)", result.extinction * 1e12)

Driven Maxwell studies
^^^^^^^^^^^^^^^^^^^^^^

Select **Empty TEM guide**, **Dielectric slab** or **Scattering post**.
The frequency-domain solver uses lowest-order
`first-kind Nédélec elements <https://defelement.org/elements/nedelec1.html>`_
on linear tetrahedra. It solves for electric edge integrals and recovers
the magnetic field from the curl. Studio uses µm for the vacuum
wavelength in this workspace. The Python solver takes meters.

The rectangular fixture has electric walls at the y limits and magnetic
walls at the x limits. The incident TEM wave travels along +z with a
peak y-directed electric field of 1 V/m and time convention exp(−iωt).
Use isotropic nonmagnetic media and a real background index. The input
uses a local TEM impedance condition. Choose a matched output or a
z-stretched output PML terminated by a conducting wall. Studio appends
the PML beyond the physical domain and excludes it from field plots.
Allow uniform material at both ports and increase the lead lengths
until near fields no longer affect the projections.

Reported reflection and transmission are the squared magnitudes of
the TEM amplitudes at the physical end planes. Complex S11 and S21
are exported as real and imaginary pairs. Above cutoff, these quantities
exclude higher-order modes. Check power balance and convergence with
mesh density, lead length and PML thickness. A small algebraic residual
alone cannot establish accuracy. A coarse PML can cause the apparent
transmission to exceed unity. The GUI permits 2,000 base grid cells and
16,000 fitted tetrahedra including the absorber. The TEM fixture does not implement arbitrary optical mode ports.

For a reproducible empty-guide check, run the following with the GUI
or SciPy extra installed.

.. code-block:: python

   from OptiFEM import box_mesh, solve_maxwell_3d

   wavelength = 1e-6  # m
   mesh = box_mesh(size=(0.3e-6, 0.25e-6, 1e-6), shape=(5, 5, 17))
   wave = solve_maxwell_3d(mesh=mesh, wavelength=wavelength)
   print(wave.s11, wave.s21)
   print(abs(wave.s11)**2 + abs(wave.s21)**2)

The exact coefficients for this one-wavelength path are zero reflection
and unit complex transmission. For 2 × 2 × 8, 4 × 4 × 16 and 6 × 6 × 24
grid cells the absolute complex transmission errors were approximately
0.0602, 0.0144 and 0.00634. The dielectric slab test also compares both
complex amplitudes with the two-interface analytical solution.

Draw a project from scratch
---------------------------

Select **New drawing** on the workspace home screen or bookmark
``http://127.0.0.1:8050/?editor`` to open a blank 4 µm by 3 µm domain. The optical model
is enabled and the first solve waits for **Run study**. For a first
calculation, click **Add rectangle**, then **Run study**.

#. In **Domain**, set the dimensions and background index. The origin
   is at the center with positive y upwards.
#. Choose **Rectangle**, **Circle** or **Ellipse** and drag on the grid.
   Click once for a default size. For **Polygon**, click 3–16 vertices
   in perimeter order and click the first again to close. Polygons must
   be convex. Escape cancels a drawing. Hold Alt to bypass grid snapping.
#. Select an object on the canvas or in the tree. Drag it to move, use
   a corner to resize or enter exact values in the properties panel.
   Center, reflect or rotate the selection with the buttons below its
   name. Arrow keys move the selected shape by 1 nm, or 10 nm with Shift.
   Press F to fit the view and Shift+F to hide or restore the model panel.
   **Duplicate** creates a copy and Ctrl/Cmd+Z undoes an edit.
#. Each new layer replaces earlier materials where they overlap.
   To cut a hole, draw a circle after the layer and choose **Subtract**
   under **Combine**. **Union** and **Intersect** also modify the
   preceding layer and use its material. Operations apply in order.
#. Select the equations in **Physics**. In **Materials**, select each
   shape and the domain to edit the active material coefficients. Values are illustrative constants.
   In **Physics** under **Boundaries**, set the conditions on the four outer sides.
#. Choose **Mesh** to inspect fitted triangles. Refine the resolution
   until curved interfaces and gaps are resolved. **Study** sets the
   optical wavelength, number of modes, target index and field order.
#. Choose **Run study**. Switch quantities in **Results** and click a
   triangle to inspect its cell value. **Pin profile** retains a comparison
   curve while you edit and solve again. Its dashed line is visible when
   the field, direction and axis length match. **CSV** writes
   centroid coordinates in µm and field samples for each triangle.

**Save JSON** stores geometry, coefficients, boundaries and study settings
as JSON. **Open** restores the drawing. Recompute to see results.
The file excludes meshes and pinned profiles. **New** starts an empty
project. Drop a JSON file on the home screen to open it.

**Keep locally** saves an editable drawing in this browser on this host
and port. Click the home icon to access saved models. Click **Keep locally**
again after editing to update the same copy. Clearing site data removes
these copies. Download JSON for a portable backup.

Compare two runs
^^^^^^^^^^^^^^^^

#. Open **Directional coupler**, run the study and choose **Keep run 1
   as reference**. In **Geometry**, set **Rail 1** center x to −0.55 µm.
#. Run again. Both maps share a color range, zoom and probe. Click either
   map or enter x and y to compare values at the same physical position.
   Each mesh supplies its own cell value. At a shared edge, either adjacent
   cell may be selected. The inspector shows current minus reference.
#. Click the line profile to move the probe along the cut. Switch between
   horizontal and vertical cuts. The profile download includes the start
   and end of each cell segment in µm and the sampled value for each run.
   **PNG** exports the current canvas or both maps together.

The comparison requires equal domain dimensions and a field with the same
name and units. For optical fields, verify mode identity before interpreting
differences. The solver ranks modes independently and normalizes each
mode to its own peak. **Log** uses a floor of one millionth of the maximum
for nonnegative fields. The probe and CSV retain the original values.
Reference runs remain in memory until cleared or the project closes.

Explore the example library
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Choose **All 36 examples** on the home screen or **Examples** in the editor. Filter by physics or search a name
or description. Each selection opens in a new tab. Thirty-five models open
as editable drawings. **EME cavity** opens the preset studio. Select
**Run study** to compute the fields for the current inputs.

* **Photonics** — Compare the silicon strip with a 100 nm slot or
  switch between the two modes of the directional coupler.
* **Fibers** — Move the cores in the twin-core fiber and compare
  the two effective indices. Inspect the radial confinement of the
  ring-core and step-index examples.
* **Coupled** — Change the voltage on the heated or Pockels strip.
  Compare temperature, electric field and mode index as applicable.
* **Thermal** — Change the volume heat source in the buried heater
  or one of the twin heaters and probe the temperature.
* **Electrical** — Change the relative permittivity of the dielectric
  inclusion and inspect the electric field at the interface.
* **Propagation** — Inspect the port powers of an EME cavity as its
  length changes.

The library images are cropped previews of the default solutions.
Each field uses its own linear color range. Use the result color bar
and probe for quantitative comparisons. The editor uses version 2
files. The preset studio at ``/examples`` retains the six original
studies and their version 1 files.

Experiments to try
^^^^^^^^^^^^^^^^^^

Choose **New** in the example library to browse the 24 additions.
The models use illustrative coefficients and a mesh chosen for quick
exploration. Refine the mesh and increase the domain before drawing
quantitative conclusions, especially for small mode splittings.

* **Three-guide array** — Run the three modes and look for the one
  with a dim center rail. In **Parameters**, increase the gap from
  160 to 300 nm. Compare the spread of the three effective indices.
* **Rib waveguide** — Change the slab thickness while keeping the
  total ridge height constant. Compare confinement with **Trapezoidal
  strip** to explore the effect of sidewall shape.
* **Lossy overlay** — Record the imaginary effective index, then
  set the film extinction coefficient to zero. In **Biaxial guide**,
  vary the xy entry and inspect the transverse electric vectors.
  **Nitride at 780 nm** uses dispersive core and cladding indices.
* **Air-hole fiber** — Adjust all six holes through the diameter
  parameter. The center is doped. The finite outer wall limits
  interpretation of cladding modes and leakage.
* **Seven-core fiber** — Compare the four returned modes across the
  hexagonal cluster. **Elliptical fiber**, **Graded-index fiber** and
  **Trench-assisted fiber** explore the effects of core shape, six
  stepped index shells and a depressed annulus.
* **Thermal crosstalk** — Set the heated rail's volume source to zero
  for a baseline. Compare the two modes before and after heating.
  **Ring-heated guide** places the heater around the core instead.
* **Push-pull modulator** — The two rails have opposite Pockels
  coefficients. Change the left boundary from +8 V to −8 V and compare
  the field distribution on each rail. This is a cross section.
  A device transmission prediction would also require propagation.
* **Current bottleneck** and **Resistive plug** — Switch between
  potential, Joule heating and temperature. Compare a narrow conducting
  neck with a lower-conductivity segment of constant width.
* **Heat spreader** and **Thermal barrier** — Change the conductivity
  of the intermediate layer and probe the temperature drop.
  **Annular heater** uses four cooled edges. **Convection cooling**
  exposes the top film coefficient.
* **Layered capacitor** — Make a horizontal cut through the stack.
  Compare electric field magnitudes with the inverse permittivities.
  **Dielectric dimer**, **Dielectric shell** and **Tilted inclusion**
  show how a gap, a cavity and sharp corners redistribute the field.
  Check mesh sensitivity near the corners.

Working with projects
^^^^^^^^^^^^^^^^^^^^^

Open projects side by side in separate tabs. Edit the active drawing's
name in its tab. Drag a divider to resize a panel. The keyboard button
lists shortcuts. Save each project before refreshing the page.
Studio serves the compiled React application and plots locally. Node.js
is only needed to rebuild the frontend.

Select **Sweep**, choose a variable, start, stop and sample count, then
click **Run sweep**. Each sample solves a copy of the drawing. Compare
modes by field shape because the plotted mode numbers follow solver rank.
Use **Stop** to interrupt an editor calculation. Completed sweep samples
remain available for CSV export until the next edit or sweep.

Edit a parameterized coupler
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Open **Directional coupler** and select **Parameters**. Define the
following quantities in order.

.. code-block:: text

   width = 500 nm
   gap = 160 nm
   pitch = width + gap

Bind both rail widths to ``width``. Set the **Center x** expressions to
``-pitch / 2`` and ``pitch / 2``, then choose **Apply parameters**.
The centers should now be at −0.33 and +0.33 µm. Change just the gap
to 320 nm and check that each rail moves outwards by 80 nm. Clear an
expression to edit its dimension directly. These constraints link
dimensions by arithmetic expressions. Length units include nm, µm,
mm and m.

* Shift-click regions or drag a selection box. Use **Group** to select
  them together and repeat the action to ungroup. Copy, paste or create
  a rectangular or circular array. Circular copies retain their orientation.
* Drag the rotation handle to turn a region. Free rotation converts a
  rectangle to a polygon and approximates an ellipse with 16 vertices.
  Check the resulting mesh before interpreting interface fields.
* Set a guide intersection in µm with **+ Guides**. Use the ruler to
  measure a separation. Right-click a selection for layer operations.
  The eye and lock controls affect drawing only. Hidden shapes still
  contribute to the solve.
* Select **Boundaries** and click an outer edge to inspect its conditions.
  Optical mirror choices are available on the left and bottom edges.

Choose materials
^^^^^^^^^^^^^^^^

Select both rails and open **Material**. Choose silicon, check the
wavelength range and click **Apply material**. Change the study wavelength
to update the real refractive index. The library links to sources including
the `silicon fit by Salzberg and Villa <https://refractiveindex.info/?shelf=main&book=Si&page=Salzberg>`_
and `fused silica fit by Malitson <https://refractiveindex.info/?shelf=main&book=SiO2&page=Malitson>`_.
Review the separate extinction coefficient and all thermal and electrical
properties for your sample. Favorites and custom materials are local
to the browser.

For isotropic loss, enter the extinction coefficient κ in the complex
index n + iκ. For anisotropy, enter a real symmetric positive definite
relative permittivity tensor in the simulation axes. Its six independent
entries are dimensionless.

Queue and reproduce studies
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Press Ctrl/Cmd+K for **Commands**. Choose **Queue configuration** to
capture the current inputs. Edit the gap and queue another configuration.
**Start queue** runs them in sequence. In **Runs**, use **Restore** to
inspect a completed calculation. **Diagnostics** reports mesh quality,
system size and available residuals. A single residual gives only the
final value. Iteration histories are available for the subspace solver.

Use **Swap panels** and **Shortcut settings** in the command palette to
customize the editor. Studio keeps recovery copies of unsaved drawings in
browser storage. Run history, queued studies and computed fields live
in the open tab. Save project JSON for later editing.

**Export Python** downloads a script that calls ``OptiFEM.builder.calculate``
with the resolved geometry and material properties. Run it with the same
OptiFEM version to print metrics and write ``optifem-fields.csv`` in the
working directory. If you change parameters or wavelength, re-export
from Studio to refresh the resolved dimensions and dispersive indices.

Inspect and export fields
^^^^^^^^^^^^^^^^^^^^^^^^^

After solving, select a field and choose **Explore**.

* The map samples triangles on a grid with 224 points along the longer
  axis. **Interpolate** uses area-weighted nodal averages and can blur
  interface jumps. Use raw cell values for quantitative checks.
* Turn on contours or choose **Line cut** and click two endpoints.
  **3D surface** plots a scalar over the same cross section and requires
  WebGL 2. The underlying simulation remains two-dimensional.
* For optical modes, **Phase & vectors** shows transverse E or H arrows
  from the complex mode samples. Animate the phase or adjust it manually.
  Arrow lengths are scaled for display and the overall phase is arbitrary.
* With a compatible reference, **Difference** shows current minus reference.
  **Relative (%)** divides that difference by the absolute reference and
  multiplies by 100. Samples at or below one billionth of the peak absolute
  reference are masked.
* Choose **SVG** for an editable figure. Raster maps and WebGL surfaces
  can appear as embedded images. **PDF** opens the browser print dialog.
  Choose landscape and enable background graphics for a dark theme.

Coupling and limits
^^^^^^^^^^^^^^^^^^^

Electrostatics and DC conduction are alternative steady models. Choose
DC current and heat transfer for Joule heating. Conductivity must be
positive in every conducting-model region. Volume heating in W/m³ adds
to the DC source. Insulated faces have zero flux. A prescribed flux is
positive inward. Convection uses the specified ambient temperature.
Each static field needs a fixed value or a positive convection term.
Adjacent fixed faces must agree at shared corners.

Optical modes use the same mesh with thermal shifts relative to 293.15 K
and an optional lab-frame r₁₁ in pm/V. All other Pockels components are
zero. Left and bottom optical walls can be electric or magnetic. The
right and top walls are electric. Effects are steady and one-way.
The editor supports up to 24 shapes and 4–64 long-axis subdivisions.
The optical solver limits the triangle count times the squared order to
26,000. The solver uses straight segments for curved interfaces.

Preset studio
-------------

Open **Examples** and choose **EME cavity** for the workflows below.

Build and compare a study
^^^^^^^^^^^^^^^^^^^^^^^^^

Choose a preset under **Model** and set its dimensions and indices.
**Coupling** sets the core response. **Study** controls wavelength,
target index, mode count, resolution, field order and symmetry.

Run the heated strip at 2 V. Choose **Pin profile**, change the bias to
3 V and press **Run study**. The dashed curve keeps the original sample
coordinates and values. **Unpin** removes it. Mode numbers refer to each
solve independently. Check mode identity before comparing branches.

**Save** downloads the current inputs as JSON. **Open** restores them.
Run the study to recompute the solution after editing.

Inspect a cross section
^^^^^^^^^^^^^^^^^^^^^^^

#. Run **Heated strip**. Select a field in **Results** to inspect
   electrical, thermal and optical quantities.
#. Choose **Directional coupler** and click **Run study**.
   Choose the second mode, then **Ex** and **Real** to compare the signs on
   the two rails. The overall complex phase is arbitrary.
#. Select **Mesh** to inspect cell boundaries. Each pixel uses the
   corresponding triangle's centroid value. Quadratic triangles are drawn
   as four straight subtriangles. Toggle **Core** to display the nominal core outline.
#. Click the map to move the dotted probe. **Auto** starts with a vertical
   cut near the center for temperature and a horizontal cut at the
   largest sampled absolute value for other fields. Choose **Horizontal**
   or **Vertical** to change direction. The probe stays at the selected
   point when switching physics and resets on the next successful run.
#. Edit the gap in µm and click **Run study**. The results and CSV
   correspond to the last successful solve. Check the residual and repeat
   at higher resolution before using a splitting or coupling length.
#. Try **Silicon strip** with **Ex parity**. This applies an electric
   mirror normal to x and a magnetic mirror normal to y. **Ey parity**
   reverses the two. For **Step-index fiber**, choose **C4 · m = 1** to
   compute a helical quarter sector. Effective areas refer to the displayed
   domain. See :doc:`sectors` for full-domain scaling.

Both rectangular dielectric presets surround the device with 0.8 µm
of cladding per side and 0.7 µm above and below. All presets use a
conducting outer boundary. For open boundaries use the
:doc:`absorber study <gallery/2D/pml_search>`. The displayed intensity is
squared electric field magnitude, with peak centroid magnitude normalized
to 1 V/m. **Log** uses base ten of absolute values with a relative floor
of ten decades. Choose linear scaling to inspect field signs.

Explore a cavity
^^^^^^^^^^^^^^^^

Choose **EME cavity** with **Full domain**, then solve. The map shows
a mode of the uniform middle section. The **Port response** graph shows reflected
and transmitted fractions for excitation by the corresponding numbered
port mode, summed over all output modes. The last point uses the entered
length. Export the 101-point sweep as CSV. Use lengths short enough to
resolve the fringes. The mode numbering follows distance to each section's
shift. Compare field shapes before interpreting corresponding ranks.

For multiple interfaces, complex amplitudes and the limits of the
propagating-mode approximation, see :doc:`eme`.

Bias a strip
^^^^^^^^^^^^

Select **Heated strip** or **Pockels strip**, choose **Full domain**, enter
the bias in volts and solve. Select **Intensity**
to inspect the tracked optical mode. CSV export includes the bias and
the real effective-index shift relative to zero bias. The accepted bias
range is −20 to 20 V. These presets illustrate the coupling methods with
synthetic default parameters.

* **Heated strip** applies voltage across the x faces. DC conductivities
  in core and background default to 25 and 5 S/m. The thermal conductivities
  are 5 and 1.4 W/(m K). The bottom is fixed at 293.15 K and all other
  surfaces are insulated. The core dn/dT is 0.00018 per K. Compare the
  vertical temperature cut at positive and negative bias.
* **Pockels strip** uses static relative permittivities of 28 and 3.9 in
  the core and background. The core xx impermeability responds to the x
  field with 30 pm/V. Reversing the bias reverses the linear contribution
  to the index shift.

Here the static raster displays cell averages of potential or temperature
and barycenter samples of field magnitude. See :doc:`multiphysics` to
choose your own coefficients, boundary conditions and mesh.
