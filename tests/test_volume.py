"""Independent references for the Studio volume models and 3D Maxwell edge solver."""

import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM.builder import calculate


@pytest.mark.parametrize("slab", [False, True])
def test_maxwell_ports(slab):
    """Compare complex amplitudes with the two-interface Fabry–Pérot solution."""
    pytest.importorskip("scipy")
    index = 1.5 if slab else 1.0
    rho = (1 - index) / (1 + index)
    phase = np.exp(2j * np.pi * index / 4)
    reference = np.exp(2j * np.pi * 0.75) * np.array([rho * (1 - phase**2), (1 - rho**2) * phase]) / (1 - rho**2 * phase**2)
    errors = []
    for n in (2, 4, 6):
        mesh = fem.box_mesh(size=[3e-7, 2.5e-7, 1e-6], shape=(n + 1, n + 1, 4 * n + 1))
        z = mesh.points[mesh.cells, 2].mean(axis=1) * 1e6
        eps = np.where((z > 0.375) & (z < 0.625), index**2, 1.0)
        wave = fem.solve_maxwell_3d(mesh=mesh, wavelength=1e-6, permittivity=eps)
        errors.append(np.max(np.abs([wave.s11, wave.s21] - reference)))
        assert wave.residual < 1e-9
        assert abs(abs(wave.s11) ** 2 + abs(wave.s21) ** 2 - 1) < 0.003
    assert errors[2] < 0.013
    assert errors[2] < errors[1] < errors[0]
    if not slab:
        assert np.mean(np.cross(wave.electric, wave.magnetic.conj()).real[:, 2]) == pytest.approx(1 / 376.73, rel=0.01)


def test_absorbing_layer():
    """Check empty-guide PML reflection, plane selection and passive loss."""
    pytest.importorskip("scipy")
    mesh = fem.box_mesh(size=[0.3, 0.25, 1.5], shape=(5, 5, 25))
    result = fem.solve_maxwell_3d(mesh=mesh, wavelength=1, pml_depth=0.5)
    assert abs(result.s11) < 0.01
    assert abs(result.s21 - 1) < 0.02
    with pytest.raises(ValueError, match="Align"):
        fem.solve_maxwell_3d(mesh=mesh, wavelength=1, pml_depth=0.51)
    with pytest.raises(ValueError, match="passive"):
        fem.solve_maxwell_3d(mesh=mesh, wavelength=1, permittivity=1 - 0.01j)


@pytest.fixture
def volume():
    """Return a homogeneous 3D conductor with two opposite electrodes."""
    return dict(
        format=3,
        physics="joule",
        size=[4, 3, 2],
        grid=[8, 6, 4],
        items=[],
        bg=dict(sigma=2, k=1, eps=1, n=1, loss=0, q=0),
        voltage=2,
        electrodes="x",
        sink="z_min",
        temperature=300,
    )


def test_joule_volume(volume):
    """Check uniform Ohmic power and one-dimensional temperature rise."""
    data = calculate(project=volume, solve=True)
    metrics = dict(data["metrics"])
    assert metrics["Joule power (W)"] == pytest.approx(12e-6)
    # The exact temperature profile is quadratic. Test P1 peak convergence.
    errors = [abs(metrics["Peak temperature (K)"] - 301)]
    for n in (2, 3):
        refined = dict(volume, grid=[8 * n, 6 * n, 4 * n])
        peak = dict(calculate(project=refined, solve=True)["metrics"])["Peak temperature (K)"]
        errors.append(abs(peak - 301))
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 0.006
    assert len(data["cells"]) == 6 * 8 * 6 * 4
    assert len(data["points"]) == 9 * 7 * 5
    volume["physics"] = "static"
    fields = calculate(project=volume, solve=True)["fields"]
    np.testing.assert_allclose(fields[1]["values"], 5e5, rtol=1e-10)


def test_construction(volume):
    """Check extrusion, subtraction, material ordering and the interactive budget."""
    solid = dict(
        kind="extrusion",
        center=[0, 0, 0],
        size=[3, 2, 2],
        points=[[-0.5, -0.5], [0.5, -0.5], [0, 0.5]],
        op="layer",
        mat=volume["bg"],
    )
    volume["items"] = [solid]
    initial = calculate(project=volume, solve=False)
    original = np.dot(initial["volumes"], initial["labels"])
    volume["items"].append(dict(solid, kind="cylinder", size=[1, 1, 2], op="subtract"))
    perforated = calculate(project=volume, solve=False)
    assert 0 < np.dot(perforated["volumes"], perforated["labels"]) < original
    volume["grid"] = [48, 48, 48]
    with pytest.raises(ValueError, match="Reduce"):
        calculate(project=volume, solve=True)


def test_wave_volume(volume):
    """Exclude computational absorber cells from the physical display grid."""
    pytest.importorskip("scipy")
    volume.update(physics="wave", size=[0.3, 0.25, 1], wavelength=1, pml=8, grid=[4, 4, 16])
    result = calculate(project=volume, solve=True)
    assert len(result["points"]) == 5 * 5 * 17
    assert max(map(max, result["cells"])) < len(result["points"])
    assert abs(complex(*result["ports"]["S11"])) < 0.01


def test_loss_and_edge_orientation():
    """Relabel vertices in an off-center lossy sample without changing its fields."""
    pytest.importorskip("scipy")
    mesh = fem.box_mesh(size=[0.35, 0.22, 1], shape=(5, 4, 17))
    x, y, z = mesh.points[mesh.cells].mean(axis=1).T
    eps = np.where((x < 0.24) & (y < 0.15) & (z > 0.38) & (z < 0.71), 2.25 + 0.2j, 1)
    first = fem.solve_maxwell_3d(mesh=mesh, wavelength=1, permittivity=eps)
    permuted = fem.FunctionSpace(points=mesh.points[::-1].copy(), cells=len(mesh.points) - 1 - mesh.cells)
    second = fem.solve_maxwell_3d(mesh=permuted, wavelength=1, permittivity=eps)
    np.testing.assert_allclose(first.electric, second.electric, atol=1e-10)
    np.testing.assert_allclose(first.magnetic, second.magnetic, atol=1e-12)
    assert abs(first.s11) ** 2 + abs(first.s21) ** 2 < 0.99


def test_fitted_box(volume):
    """Check all six off-grid faces, exact material volume and conforming refinement."""
    center = np.array([0.13, -0.17, 0.07])
    width = 1.1
    solid = dict(kind="box", center=center.tolist(), size=[width] * 3, op="layer", mat=volume["bg"])
    volume["items"] = [solid]
    count = 0
    for target in (0, 0.21):
        solid["meshSize"] = target
        result = calculate(project=volume, solve=True)
        assert len(result["cells"]) > count
        count = len(result["cells"])
        points = np.asarray(result["points"])
        cells = np.asarray(result["cells"])
        tetrahedra = points[cells]
        inside = np.asarray(result["labels"]) == 1
        assert np.all(np.abs(tetrahedra[inside] - center) <= width / 2 + 1e-12)
        outside = tetrahedra[~inside] - center
        assert np.all(((outside.min(axis=1) >= width / 2 - 1e-12) | (outside.max(axis=1) <= -width / 2 + 1e-12)).any(axis=1))
        assert np.dot(result["labels"], result["volumes"]) == pytest.approx(width**3, abs=1e-11)
        assert sum(result["volumes"]) == pytest.approx(24)
        assert dict(result["metrics"])["Joule power (W)"] == pytest.approx(12e-6)
        quality = result["quality"]
        assert sum(quality["histogram"]) == count == quality["total"]
        assert 0 < quality["minimum"] <= quality["median"] <= 1
        assert quality["aspect"] >= 1
        # Every face with a single owner must lie on the exterior.
        faces = np.concatenate([np.delete(cells, i, axis=1) for i in range(4)])
        unique, counts = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
        assert counts.max() == 2
        boundary = points[unique[counts == 1]]
        assert np.all(((np.ptp(boundary, axis=1) < 1e-12) & np.isclose(abs(boundary[:, 0]), np.array(volume["size"]) / 2)).any(axis=1))


def test_boolean_materials(volume):
    """Subtraction reveals the layer underneath a group of off-grid boxes."""
    base = dict(kind="box", center=[0, 0, 0], size=[1.7] * 3, op="layer", mat=volume["bg"])
    volume["items"] = [base, dict(base, size=[1.3] * 3), dict(base, size=[0.6] * 3, op="subtract")]
    result = calculate(project=volume, solve=False)
    measures = np.bincount(result["labels"], weights=result["volumes"])
    np.testing.assert_allclose(measures, [24 - 1.7**3, 1.7**3 - 1.3**3 + 0.6**3, 1.3**3 - 0.6**3])


def test_sphere_refinement(volume):
    """Measure geometric convergence against the analytical sphere volume."""
    sphere = dict(kind="sphere", center=[0, 0, 0], size=[1.6] * 3, op="layer", mat=volume["bg"])
    volume["items"] = [sphere]
    errors = []
    for target in (0.4, 0.2):
        sphere["meshSize"] = target
        result = calculate(project=volume, solve=False)
        errors.append(abs(np.dot(result["labels"], result["volumes"]) / (4 * np.pi * 0.8**3 / 3) - 1))
    assert errors[1] < errors[0]
    assert errors[1] < 0.05
    sphere["meshSize"] = 1e-6
    with pytest.raises(ValueError, match="100,000"):
        calculate(project=volume, solve=False)


def test_fitted_pml(volume):
    """Keep the PML plane fixed when slab interfaces lie between grid lines."""
    pytest.importorskip("scipy")
    slab = dict(kind="box", center=[0, 0, 0.017], size=[0.3, 0.25, 0.23], op="layer", mat=volume["bg"])
    volume.update(physics="wave", size=[0.3, 0.25, 1], wavelength=1, pml=8, grid=[4, 4, 16], items=[slab])
    result = calculate(project=volume, solve=True)
    assert np.dot(result["labels"], result["volumes"]) == pytest.approx(0.3 * 0.25 * 0.23)
    assert np.max(np.array(result["points"])[:, 2]) == pytest.approx(0.5)
    assert result["quality"]["total"] > len(result["cells"])
    assert abs(complex(*result["ports"]["S11"])) < 0.01


def test_selected_contact(volume):
    """Ground a buried plane. Check the exact piecewise-linear voltage in volts."""
    volume.update(physics="static", items=[dict(kind="box", center=[1, 0, 0], size=[2, 3, 2], op="layer", mat=volume["bg"])])
    mesh = calculate(project=volume, solve=False)
    points = np.array(mesh["points"])
    cells = np.array(mesh["cells"])
    faces = np.concatenate([np.delete(cells, i, axis=1) for i in range(4)])
    interior = faces[np.all(np.isclose(points[faces, 0], 0), axis=1)]
    volume["contacts"] = {"ground": {"meshId": mesh["meshId"], "faces": np.unique(np.sort(interior, axis=1), axis=0).tolist()}}
    result = calculate(project=volume, solve=True)
    np.testing.assert_allclose(result["fields"][0]["values"], np.maximum(-points[:, 0], 0), atol=1e-10)
    with pytest.raises(ValueError, match="Mesh changed"):
        calculate(project=dict(volume, grid=[10, 6, 4]), solve=True)
    volume["contacts"]["ground"]["faces"] = [[0, 0, 0]]
    with pytest.raises(ValueError, match="interface triangles"):
        calculate(project=volume, solve=True)


def test_rotated_box(volume):
    """Compare fitted volume in µm³ for a box rotated about its local z axis."""
    volume["items"] = [dict(kind="box", angle=30, center=[0, 0, 0], size=[1.6, 1, 1.1], meshSize=0.13, op="layer", mat=volume["bg"])]
    result = calculate(project=volume, solve=False)
    assert np.dot(result["labels"], result["volumes"]) == pytest.approx(1.76, rel=0.08)


def test_bridge_refinement(volume):
    """Check that the Studio presets resolve the conductor near its bore progressively."""
    bridge = dict(kind="box", center=[0, 0, 0], size=[4, 1.5, 0.4], op="layer", mat=dict(volume["bg"], sigma=50))
    bore = dict(bridge, kind="cylinder", size=[0.95, 0.95, 1], op="subtract")
    volume.update(items=[bridge, bore], bg=dict(volume["bg"], sigma=0.01))
    previous_count = previous_local = 0
    previous_size = np.inf
    for grid in ([8, 6, 6], [16, 12, 10], [24, 18, 14]):
        result = calculate(project=dict(volume, grid=grid), solve=False)
        centers = np.asarray(result["points"])[result["cells"]].mean(axis=1)
        near_bore = (np.asarray(result["labels"]) == 1) & (np.linalg.norm(centers[:, :2], axis=1) < 0.65)
        size = np.median(np.cbrt(np.asarray(result["volumes"])[near_bore]))
        assert len(result["cells"]) > previous_count
        assert near_bore.sum() > previous_local
        assert size < previous_size
        previous_count, previous_local, previous_size = len(result["cells"]), near_bore.sum(), size


def test_parallel_conductor_samples(volume):
    """Preserve the current jump in A/m² for parallel conductors under uniform bias."""
    volume.update(physics="current", items=[dict(kind="box", center=[0, 0.9, 0], size=[4, 1.2, 2], op="layer", mat=dict(volume["bg"], sigma=5))])
    data = calculate(project=volume, solve=True)
    current = next(field for field in data["fields"] if field["name"] == "Current density")
    expected = np.where(np.asarray(data["labels"]) == 1, 5, 2) * 2 / 4e-6
    np.testing.assert_allclose(current["cellValues"], expected, rtol=1e-10)
    interface = np.isclose(np.asarray(data["points"])[:, 1], 0.3)
    blended = np.asarray(current["values"])[interface]
    assert blended.size and np.all((blended > 1e6) & (blended < 2.5e6))
