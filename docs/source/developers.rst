Developer guide
===============

OptiFEM exposes a Python API over a C++17 finite element core. For changes
to the browser, project editor or plots, use the
`Studio developer guide <https://martinpdes.github.io/OptiFEM-Studio/docs/latest/developers.html>`__.

Build a local checkout
----------------------

Use CPython 3.12–3.14 and a C++17 compiler. From the repository root in an
activated development environment, install the editable package and check
which copy Python loads.

.. code-block:: console

   python -m pip install -e ".[dev,documentation]"
   python -c "import OptiFEM as fem; print(fem.__version__, fem.__file__)"
   python examples/fiber.py

The fiber example solves the fundamental mode at 1550 nm. Its effective
index should lie between the cladding and core indices. If it does not,
check the length units and the core cell labels before changing the solver.

Trace a calculation
--------------------

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Layer
     - What to check
   * - Python interface
     - Follow the public entry point from ``OptiFEM/__init__.py``.
       Document shapes, units, conventions and optional return values.
   * - Physical model
     - See ``OptiFEM/devices.py`` for port tracking and
       ``OptiFEM/contact.py`` for interface laws. Keep region labels
       consistent when a mesh changes.
   * - Native implementation
     - Follow ``cpp/bindings.cpp`` into ``cpp/optifem.hpp`` and the
       corresponding assembly or solver implementation. Reinstall the
       editable package after native edits.
   * - Evidence
     - Put the regression in ``tests/`` and a runnable demonstration in
       ``docs/examples/``. Explain the boundary conditions and the
       independent comparison in the example.

Test a change
-------------

For a change to contact resistance, start with a pair of components in
series. Check the temperature jump and the through-flux separately.
A shared temperature at the interface would hide the effect of a
nonzero resistance. Include the perfectly bonded limit.

.. code-block:: console

   python -m pytest tests/test_contact.py
   make native
   make check PYTHON=python
   make docs PYTHON=python

Use :doc:`verification` to choose reference observables. For nearly
degenerate modes, compare subspaces because eigenvectors can rotate within
a group. For timing changes, follow :doc:`scalability` and report thread
counts, mesh size, tolerance and peak memory alongside the result.

Publish an example
------------------

Place the setup, SI inputs, solve and observable in execution order.
Use the gallery topic mapping in ``docs/source/conf.py`` and keep existing
example paths stable. To refresh changed previews, install the
``documentation,thumbnails`` extras and Chromium, then run
``make thumbnails PYTHON=python``. Inspect the figure and mesh at gallery
size and include the updated PNG from ``docs/source/_static/previews/``.

Review ``build/docs/index.html`` and the rendered example. Describe the
change in ``CHANGELOG.md`` and run ``make release-check PYTHON=python``
before proposing a release.

.. toctree::
   :maxdepth: 1
   :caption: Implementation details

   native

Public API and compatibility
----------------------------

The v1 candidate surface is the names in ``OptiFEM.__all__`` and their
documented public members. The contract test compares constructors, public
methods, property access and parameter conventions against
``tests/public_api.json``. Inspect changes before accepting an intentional
break. From an editable checkout, run the following and review the diff.

.. code-block:: console

   python tests/test_api_contract.py > tests/public_api.json
   git diff -- tests/public_api.json
   python -m pytest tests/test_api_contract.py tests/test_geometry_stress.py

The snapshot records return types for top-level functions. Nonprimitive
defaults appear as an ellipsis. Physical regressions still need to cover
array shape, SI units, convergence and the meaning of returned data.
Experimental modules and names outside the documented surface can change.
Remove superseded names directly during the development cycle. A stable 1.x
contract requires a major version change for incompatible signatures or units.

Use ``ValueError`` for invalid parameter values and ``TypeError`` for
unsupported types. Catch ``OptiFEM.ConvergenceError`` to handle exhausted
numerical iterations separately from input errors. It derives from
``RuntimeError``. An unsuccessful solve should never replace the last
accepted field. Check the residual, boundary conditions and mesh before
changing the solver. Methods that return convergence histories can expose
an explicit unsuccessful status for analysis.

For exactly three triangles, a 3 by 3 array could mean either a global
tensor or three local diagonals. Supply a length-three uniform diagonal
or an explicit tensor per cell with shape (3, 3, 3).

Run ``python validation/vector_capacity.py`` for the vector TE10 study
and ``python validation/scaling_targets.py --large`` for the multi-solver
capacity studies. Record hardware, interpreter, engine revision, residuals
and problem size with the timings. Peak RSS is cumulative within each
process. These examples exercise specific geometries and boundary data.
