"""Analytical volumes and imported interfaces for the native mesher."""

import struct
import numpy as np
import pytest
import OptiFEM as fem


@pytest.mark.parametrize("kind", ["ellipsoid", "cylinder", "rotated_box", "implicit"])
def test_solid_volume(*, kind: str) -> None:
    """Allow three percent volume error at the default surface spacing."""
    sample = fem.Sample(size=(2, 2, 2), origin=(-1,) * 3)
    rotation = [[0.8, 0.6, 0], [-0.6, 0.8, 0], [0, 0, 1]]
    if kind == "ellipsoid":
        sample.add_ellipsoid(name="object", center=(0, 0, 0), radii=(0.4, 0.5, 0.6), rotation=rotation)
        exact = 4 * np.pi * 0.4 * 0.5 * 0.6 / 3
    elif kind == "cylinder":
        sample.add_cylinder(name="object", center=(0, 0, 0), radius=0.4, height=0.9, rotation=[[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
        exact = np.pi * 0.4**2 * 0.9
    elif kind == "rotated_box":
        sample.add_rotated_box(name="object", center=(0, 0, 0), size=(0.7, 0.6, 0.5), rotation=rotation)
        exact = 0.7 * 0.6 * 0.5
    else:
        sample.add_implicit(name="object", lower=(-0.5,) * 3, upper=(0.5,) * 3, distance=lambda p: np.linalg.norm(p) - 0.5)
        exact = 4 * np.pi * 0.5**3 / 3
    mesh = sample.mesh(resolution=0.35, workers=2)
    assert mesh.measures[mesh.cell_labels == 1].sum() == pytest.approx(exact, rel=0.03)
    assert mesh.measures.sum() == pytest.approx(8)
    assert mesh.boundary_measures.sum() == pytest.approx(24)


@pytest.mark.parametrize("operation", ["union", "intersection", "difference"])
def test_boolean(*, operation: str) -> None:
    """Compare two overlapping equal spheres with their spherical cap volumes."""
    sample = fem.Sample(size=(2, 2, 2), origin=(-1,) * 3)
    for name, x in (("left", -0.2), ("right", 0.2)):
        sample.add_sphere(name=name, center=(x, 0, 0), radius=0.5)
    sample.combine(name="result", first="left", second="right", operation=operation)
    mesh = sample.mesh(resolution=0.3)
    sphere = 4 * np.pi * 0.5**3 / 3
    lens = 2 * np.pi * 0.3**2 * (0.5 - 0.3 / 3)
    expected = {"intersection": lens, "union": 2 * sphere - lens, "difference": sphere - lens}
    assert mesh.region_names == ("background", "result")
    assert mesh.measures[mesh.cell_labels == 1].sum() == pytest.approx(expected[operation], rel=0.06)


@pytest.mark.parametrize("binary", [True, False])
def test_stl(*, tmp_path, binary: bool) -> None:
    """Read both STL encodings and reject an open surface."""
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    faces = vertices[[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]]
    path = tmp_path / "tet.stl"
    if binary:
        path.write_bytes(bytes(80) + struct.pack("<I", 4) + b"".join(struct.pack("<12fH", 0, 0, 0, *face.ravel(), 0) for face in faces))
    else:
        path.write_text("solid tet\n" + "".join("facet normal 0 0 0\nouter loop\n" + "".join(f"vertex {x} {y} {z}\n" for x, y, z in face) + "endloop\nendfacet\n" for face in faces) + "endsolid\n")
    sample = fem.Sample(size=(2, 2, 2))
    sample.add_stl(name="tet", path=path, offset=(0.5,) * 3)
    mesh = sample.mesh(resolution=0.25)
    assert mesh.measures[mesh.cell_labels == 1].sum() == pytest.approx(1 / 6, rel=0.1)
    path.write_text("vertex 0 0 0\nvertex 0 1 0\nvertex 1 0 0\n" * 4)
    with pytest.raises(ValueError):
        sample.add_stl(name="open", path=path)


def test_geometry_errors() -> None:
    """Reject invalid rotations and nonfinite callback evaluations."""
    sample = fem.Sample(size=(1, 1, 1))
    with pytest.raises(ValueError):
        sample.add_ellipsoid(name="bad", center=(0.5,) * 3, radii=(0.1,) * 3, rotation=np.zeros((3, 3)))
    sample.add_implicit(name="bad", lower=(0,) * 3, upper=(1,) * 3, distance=lambda p: np.nan)
    with pytest.raises(ValueError, match="Nonfinite"):
        sample.mesh(resolution=0.25, workers=2)


def test_gmsh_import() -> None:
    """Import a physical group from a live optional Gmsh model."""
    gmsh = pytest.importorskip("gmsh")
    if gmsh.isInitialized():
        pytest.skip("An external model is already active")
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        model = gmsh.model
        model.add("test")
        volume = model.occ.addBox(0, 0, 0, 1, 1, 1)
        model.occ.synchronize()
        group = model.addPhysicalGroup(3, [volume])
        model.setPhysicalName(3, group, "box")
        model.mesh.generate(3)
        mesh = fem.from_gmsh(model=model, scale=1e-3)
    finally:
        gmsh.finalize()
    assert mesh.region_names == ("background", "box")
    assert np.all(mesh.cell_labels == 1)
    assert mesh.measures.sum() == pytest.approx(1e-9, abs=1e-20)
