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
    "gallery/3D/polarized_cube": {"title": "Rotate a scattering pattern", "tags": ["Maxwell", "scattering"]},
    "gallery/3D/source_scan": {"title": "Scan a surface source", "tags": ["diffusion"]},
    "gallery/1D/slab_balance": {"title": "Check a diffusion solution", "tags": ["diffusion"]},
}
# Topic order controls the gallery while source folders keep published links stable.
topics = {
    "Digital laboratory": ["array_lobes", "heated_bus", "splitter_design", "mirror_sag", "bead_capture", "alignment_budget", "defect_light", "sorting_speed"],
    "CAD imports": ["cad_assembly", "cad_component", "cad_sink"],
    "Scalable engineering studies": ["bragg_scan", "moving_film", "lossy_window", "cooling_map", "sensor_archive"],
    "Device design and verification": ["heated_ring", "vector_cavity", "guided_volume", "port_topology"],
    "Mechanical and field validation": ["field_benchmarks", "thermal_layout"],
    "Fiber modes and optical vortices": ["fiber_mode", "higher_modes", "fiber_vortex", "fiber_launch", "core_confinement"],
    "Polarization and symmetry": ["vector_fiber", "crystal_tilt", "fiber_parity", "cyclic_fiber", "angular_classes"],
    "Waveguides and directional couplers": ["vector_waveguide", "coupler_modes", "rail_transfer", "width_sensitivity", "pml_search"],
    "Photonic bands and resonances": ["bragg_bands", "lossy_cavity", "birefringent_cell", "mode_converter", "modal_network", "dipole_array", "metal_dispersion"],
    "Coupled fields and feedback": ["thermal_feedback", "mesh_exchange", "adaptive_heater", "coupled_newton"],
    "Mirrors and cavities": ["eme_interface", "eme_mirror", "eme_cavity"],
    "3D Maxwell scattering and transmission": ["polarized_cube", "film_spectrum", "resonant_film", "maxwell_restarts"],
    "Electric fields and electro-optics": ["capacitor_field", "patterned_electrode", "pockels_sweep"],
    "Heat transfer and thermo-optics": ["ring_heater", "thermal_slab", "joule_heat", "self_heating", "pulse_diffusion", "thermo_optic"],
    "Light transport and diffusion": ["slab_balance", "layered_slab", "internal_source", "harmonic_diffusion", "source_scan", "absorber_shadow"],
    "Meshing and refinement": ["local_mesh", "adaptive_source", "octree_corner", "quadratic_tetrahedra"],
    "Convergence and solver performance": ["mode_convergence", "sweep_recycling", "parallel_assembly", "preconditioned_diffusion", "repeated_systems", "sparsity"],
}
documents = {script.stem: f"gallery/{section}/{script.stem}" for section in sections for script in sorted((examples_root / section).glob("*.py"))}
examples = {}
for topic, names in topics.items():
    for name in names:
        document = documents[name]
        examples[document] = {**featured.get(document, {}), "section": topic}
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
        gallery={"index": "gallery/index", "card_width": 248, "examples": examples, "search": True, "filters": True},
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
