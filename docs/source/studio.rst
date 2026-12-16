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

Draw a project from scratch
---------------------------

The editor opens with an empty 4 µm by 3 µm domain. The optical model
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
   **Duplicate** creates a copy and Ctrl/Cmd+Z undoes an edit.
#. Each new layer replaces earlier materials where they overlap.
   To cut a hole, draw a circle after the layer and choose **Subtract**
   under **Combine**. **Union** and **Intersect** also modify the
   preceding layer and use its material. Operations apply in order.
#. Select **Physics**, then select each shape and the domain again to
   set the active material coefficients. Values are illustrative constants.
   In **Boundaries**, set the conditions on the four outer sides.
#. Choose **Mesh** to inspect fitted triangles. Refine the resolution
   until curved interfaces and gaps are resolved. **Study** sets the
   optical wavelength, number of modes, target index and field order.
#. Choose **Run study**. Switch quantities in **Results** and click a
   triangle to inspect its cell value. **Pin profile** retains a comparison
   curve while you edit and solve again. Its dashed line is visible when
   the field, direction and axis length match. **CSV** writes
   centroid coordinates in µm and field samples for each triangle.

**Save** stores geometry, coefficients, boundaries and study settings
as JSON. **Open** restores the drawing. Recompute to see results.
The file excludes meshes and pinned profiles. **New** starts an empty
project.

Explore the example library
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Choose **Examples** in the top bar. Filter by physics or search a name
or description. Each selection opens in a new tab. Eleven models open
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
