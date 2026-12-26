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
