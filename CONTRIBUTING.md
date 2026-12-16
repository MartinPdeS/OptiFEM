# Contributing to OptiFEM

Use your development Python environment to run the following commands.

```sh
python -m pip install -e ".[dev,documentation]"
make check PYTHON=python
make docs PYTHON=python
```

After changing a mesh or figure, regenerate the thumbnails with
`python -m pip install -e ".[documentation,thumbnails]"`,
`python -m playwright install chromium` and `make thumbnails PYTHON=python`.
For an existing Chrome installation, pass `BROWSER_PATH="/path/to/chrome"`
to make and skip the Chromium download.

The target builds the examples, captures each embedded Plotly figure
with Playwright and refreshes the gallery with the new PNGs. Each example
selects its image with `sphinx_gallery_thumbnail_path`. Commit the images
in `docs/source/_static/previews/` with the examples. Regular documentation
builds use those files and require no browser.

Update `readme.yml` to change the project README, then run `make readme`.
Run `make release-check` to verify version metadata.

`make tag VERSION=vX.Y.Z` creates a local release commit and annotated tag.
Configure the `PYPI_API_TOKEN` and `ANACONDA_API_TOKEN` repository secrets and
enable GitHub Pages before using `make release patch`, `minor`, or `major`.
The release command pushes the release commit and tag.

## Optical examples

Run `python examples/slab.py` and `python examples/fiber.py` from the checkout.
Install the optional `preview` extra and run `python validation/preview.py`
to generate a standalone `optifem-preview.html` in the working directory.
The cross-package comparison in `validation/compare.py` requires MomentRT
and PyFiberModes. Reinstall the editable package after editing C++ sources.

Use `python validation/scan_preview.py` for the interactive diffusion scan.
Run `python validation/benchmark.py` for paired batch and separate solves and
an LP01 refinement study. Set BLAS and OpenMP thread counts to one when
comparing runs. Timing includes sparse assembly and factorization and
excludes mesh generation.

## C++17 core

The standalone library has no Python or NumPy dependency. Use CMake 3.21 or
newer and a C++17 compiler. From the repository root, run

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --config Release
ctest --test-dir build/native -C Release --output-on-failure
```

To embed the library, use `add_subdirectory(path/to/OptiFEM)` and link to
`OptiFEM::optifem`. The two builds share the source files and pinned headers
listed in `third_party/NOTICE.txt`. See `tests/native.cpp` for both solvers.
The space owns its geometry. A diffusion solver owns its factors and load
maps, and can continue solving after the space is destroyed. Native calls
return independent matrices. Python mesh views retain the native space.

## Python support and automation

Target CPython 3.12, 3.13 and 3.14. Run `make native` to check the C++17
library independently of Python. The wheel job builds from a source
distribution on Linux x86-64, macOS ARM64 and Windows AMD64, then runs the
examples outside the checkout. The optional Gmsh check uses its own job.
The Python coverage report excludes the C++ core.

The documentation job runs the gallery against an installed wheel with
Sphinx warnings treated as errors. Keep the executable tutorials in
`docs/examples`. Store the generated homepage image in
`docs/source/_static/mode.png`. Regenerate it with `python docs/cover.py`
if the reference mode changes. Run `make docs` and open
`build/docs/index.html` to review the result. Gallery output is generated
during the build and excluded from Git.

Update the Python requirements, wheel selectors, Conda recipe and workflow
matrices together. Run `make check` and `python -m martinpdes_maintenance.cli
doctor --strict` before a release. The versioned tag workflow uses the
shared MPSActions release pipeline. Branch and pull request builds do not
publish packages. Keep an Unreleased section and its link in CHANGELOG.md
so the maintenance tool can roll entries into the next version.

## Browser studio

Install the Python GUI extra for local development. Use Node.js and npm only
when changing the frontend. From `frontend/`, run `npm ci` and `npm run build`.
Commit the generated files in `OptiFEM/assets` alongside the TypeScript sources.
Start `OptiFEM` and check both the drawing editor and `/examples`. The FastAPI
server streams drawing jobs over `/api/run` and serves preset studies through
`/api/section/preset`. Run the optional API tests with the GUI extra and httpx.

When changing gallery models, regenerate the field previews from the
`frontend/` directory after `npm ci`. Run `python previews.py` with the
OptiFEM checkout, Matplotlib and Pillow installed, then `npm run build`.
The gallery loads the same inputs used to compute the previews. The
generated `src/previews.ts` keeps those images available offline.
