Plotly mode studio
==================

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

Inspect a cross section
-----------------------

#. Start with **Directional coupler**. The first calculation runs on load.
   Choose the second mode, then **Ex** and **Real** to compare the signs on
   the two rails. The overall complex phase is arbitrary.
#. Select **Mesh** to inspect cell boundaries. Each pixel uses the
   corresponding triangle's centroid value. Quadratic triangles are drawn
   as four straight subtriangles. The dotted probe passes through the
   largest sampled absolute value of the displayed quantity.
#. Edit the gap in µm and click **Solve modes**. The results and CSV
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
----------------

Choose **EME cavity** with **Full domain**, then solve. The map shows
a mode of the uniform middle section. The lower graph shows reflected
and transmitted fractions for excitation by the corresponding numbered
port mode, summed over all output modes. The last point uses the entered
length. Export the 101-point sweep as CSV. Use lengths short enough to
resolve the fringes. The mode numbering follows distance to each section's
shift. Compare field shapes before interpreting corresponding ranks.

For multiple interfaces, complex amplitudes and the limits of the
propagating-mode approximation, see :doc:`eme`.

Bias a strip
------------

Select **Heated strip** or **Pockels strip**, choose **Full domain**, enter
the bias in volts and solve. Switch from the static map to **Intensity**
to inspect the tracked optical mode. CSV export includes the bias and
the real effective-index shift relative to zero bias. The accepted bias
range is −20 to 20 V. These presets illustrate the coupling methods with
synthetic parameters.

* **Heated strip** applies voltage across the x faces. DC conductivities
  in core and background are 25 and 5 S/m. The thermal conductivities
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
