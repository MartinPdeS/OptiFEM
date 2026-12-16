"""Build the OptiFEM scientific gallery against the installed extension."""

import os
import sys
from importlib.machinery import PathFinder
from pathlib import Path
from martinpdes_docs import configure

# A wheel build leaves .egg-info in the checkout. Hide it from distribution
# lookup when a separate installation provides the compiled package.
checkout = Path(__file__).resolve().parents[2]
installed_paths = [entry for entry in sys.path if Path(entry).resolve() != checkout]
if PathFinder.find_spec("OptiFEM", installed_paths) is not None:
    sys.path[:] = installed_paths

sections = ["1D", "2D", "3D", "extra"]
examples_root = Path(__file__).resolve().parents[1] / "examples"
featured = {
    "gallery/2D/fiber_mode": {"title": "Map a guided fiber mode", "tags": ["fiber"]},
    "gallery/3D/local_mesh": {"title": "Refine one inclusion", "tags": ["mesh"]},
    "gallery/3D/source_scan": {"title": "Scan a surface source", "tags": ["diffusion"]},
    "gallery/1D/slab_balance": {"title": "Check a diffusion solution", "tags": ["diffusion"]},
}
examples = {f"gallery/{section}/{script.stem}": featured.get(f"gallery/{section}/{script.stem}", {}) for section in sections for script in sorted((examples_root / section).glob("*.py"))}
globals().update(
    configure(
        project="OptiFEM",
        package="OptiFEM",
        version="auto",
        author="Martin Poinsinet de Sivry-Houle",
        repository="MartinPdeS/OptiFEM",
        docs_root=Path(__file__).resolve().parent,
        prefer_installed_package=True,
        profile="scientific-gallery",
        logo="../images/logo-light.svg",
        favicon="_static/mesh.svg",
        logo_text="",
        logo_alt_text="OptiFEM",
        projects={
            "MomentRT": "https://martinpdes.github.io/MomentRT/",
            "PyFiberModes": "https://martinpdes.github.io/PyFiberModes/",
        },
        homepage={
            "eyebrow": "Computational optics",
            "description": "Solve for guided modes, map light transport in tissue and test mesh convergence with Python and a C++ finite element core.",
            "links": {"Get started": "getting_started", "Explore examples": "gallery/index"},
            "install": "python -m pip install OptiFEM",
            "image": "_static/mode.png",
            "image_alt": "Computed fundamental mode at 1550 nm with a triangular mesh overlay. The dashed circle marks the fiber core.",
            "featured": list(featured),
        },
        gallery={"index": "gallery/index", "card_width": 248, "examples": examples},
        gallery_sections=sections,
        figures=("matplotlib", "plotly"),
        html_css_files=["gallery.css"],
        gallery_options={"run_stale_examples": os.environ.get("OPTIFEM_REFRESH_GALLERY") == "1", "thumbnail_size": (740, 400), "abort_on_example_error": True, "capture_repr": (), "matplotlib_animations": False},
        autodoc_default_options={"members": True, "member-order": "bysource"},
        html_theme_options={"check_switcher": False, "logo": {"image_dark": "../images/logo-dark.svg"}},
    )
)
html_js_files = [*globals()["html_js_files"], "gallery.js"]
numpydoc_show_class_members = False
# Refresh both logo variants on incremental builds as well as clean builds.
html_static_path = [*globals()["html_static_path"], "../images"]
