import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM.layer_mesh import layer_mesh
from OptiFEM.mesh_checks import validate_mesh
from OptiFEM.swept_mesh import sweep_section


def test_swept_core_flux():
    guide = fem.Waveguide(size=(4e-6, 2e-6), background=1.44)
    guide.add_rectangle(name="core", width=2e-6, height=1e-6, material=1.5)
    section = layer_mesh(guide=guide, shape=(6, 8)).space
    z = np.array([-2e-6, -1.7e-6, 0, 2e-6])
    sweep = sweep_section(section=section, planes=z, intersections=True)
    m = sweep.space
    validate_mesh(points=m.points, cells=m.cells, expected_measure=32e-18, require_positive=True, intersections=False)
    assert m.region_names == section.region_names
    np.testing.assert_array_equal(m.cell_labels, section.cell_labels[sweep.triangles])
    np.testing.assert_allclose(np.bincount(sweep.intervals, weights=m.measures), 8e-12 * np.diff(z))
    np.testing.assert_allclose(np.bincount(m.cell_labels, weights=m.measures), [24e-18, 8e-18])
    # Parallel conduction through the guide with insulated side walls.
    axial = m.points[:, 2]
    ends = np.flatnonzero(abs(axial) == 2e-6)
    matrix = m.stiffness(coefficient=1.0 + 4 * m.cell_labels)
    r = fem.ConstrainedSystem(matrix=matrix, dofs=ends, values=axial[ends] / 4e-6).solve(rhs=np.zeros(len(axial)))
    np.testing.assert_allclose(r.values, axial / 4e-6, atol=1e-10)
    assert r.values @ (matrix @ r.values) == pytest.approx(4e-6, abs=1e-15)


def test_mixed_winding_and_budget():
    m = fem.FunctionSpace(points=[[0, 0], [1, 0], [0, 1], [1, 1]], cells=[[0, 1, 2], [1, 2, 3]])
    result = sweep_section(section=m, planes=[0, 1], max_cells=6)
    validate_mesh(points=result.space.points, cells=result.space.cells, expected_measure=1, require_positive=True)
    for z in ([0], [0, 0], [1, 0], [0, np.nan], [0, 1, 2]):
        with pytest.raises(ValueError):
            sweep_section(section=m, planes=z, max_cells=6)


def test_modal_heating():
    guide = fem.Waveguide(size=(4e-6, 6e-6), background=1.44)
    guide.add_rectangle(name="core", width=4e-6, height=0.4e-6, material=3.45)
    section = layer_mesh(guide=guide, shape=(20, 30))
    index = section.refractive_index(wavelength=1.55e-6)
    effective, modes = fem.solve_modes(space=section.space, wavelength=1.55e-6, refractive_index=index.real)
    assert 1.44 < effective[0] < 3.45
    u = modes[section.space.cells, 0]
    intensity = (np.sum(u**2, axis=1) + np.sum(u, axis=1) ** 2) / 12
    assert intensity @ section.space.measures == pytest.approx(1)
    sweep = sweep_section(section=section.space, planes=np.linspace(0, 2e-6, 6))
    mesh = sweep.space
    heat = intensity[sweep.triangles] * (mesh.cell_labels == 1)
    absorbed = 1e-3
    heat *= absorbed / (heat @ mesh.measures)
    rhs = np.bincount(mesh.cells.ravel(), weights=np.repeat(heat * mesh.measures / 4, 4))
    wall = np.unique(mesh.boundary_facets)
    matrix = mesh.stiffness(coefficient=np.where(mesh.cell_labels == 1, 100.0, 1.4))
    result = fem.ConstrainedSystem(matrix=matrix, dofs=wall, values=np.zeros(len(wall))).solve(rhs=rhs)
    assert result.values.max() > 0
    assert (rhs - matrix @ result.values)[wall].sum() == pytest.approx(absorbed, rel=1e-9)
