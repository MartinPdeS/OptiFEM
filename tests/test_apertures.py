import numpy as np
import pytest
import OptiFEM as fem


def test_apertures():
    mesh = fem.box_mesh(size=(0.75, 0.4, 0.65), shape=(4, 3, 6))
    faces = [mesh.face_indices(name=n) for n in ("z_min", "z_max", "x_min")]
    original = fem.MaxwellVolume(mesh=mesh, port_axis=2).ports(wavelength=1)
    pair = fem.MaxwellVolume(mesh=mesh, port_faces=faces[:2]).ports(wavelength=1)
    np.testing.assert_allclose(pair.beta, original.beta, rtol=1e-9)
    np.testing.assert_allclose(abs(pair.scattering), abs(original.scattering), atol=1e-9)
    model = fem.MaxwellVolume(mesh=mesh, port_faces=faces)
    S = model.ports(wavelength=1).scattering
    assert model.port_counts == (1, 1, 1)
    np.testing.assert_allclose(S, S.T, atol=1e-9)
    np.testing.assert_allclose(S.conj().T @ S, np.eye(3), atol=1e-9)
    assert abs(S[2, 0]) > 1e-3
    with pytest.raises(ValueError, match="planar"):
        fem.MaxwellVolume(mesh=mesh, port_faces=[np.r_[faces[0], faces[2]], faces[1]])
    with pytest.raises(ValueError, match="disjoint"):
        fem.MaxwellVolume(mesh=mesh, port_faces=[faces[0], faces[0]])


def test_rotated_launch():
    """Rotating the device preserves power and propagation constants."""
    mesh = fem.box_mesh(size=(0.75, 0.4, 0.65), shape=(4, 3, 6))
    original = fem.MaxwellVolume(mesh=mesh, port_axis=2).ports(wavelength=1)
    rotation = np.array([[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]])
    tilted = fem.FunctionSpace(points=mesh.points @ rotation.T, cells=mesh.cells)
    z = (tilted.points @ rotation[:, 2])[tilted.boundary_facets]
    ends = [np.flatnonzero(np.isclose(z, plane).all(1)) for plane in [z.min(), z.max()]]
    ports = fem.MaxwellVolume(mesh=tilted, port_faces=ends).ports(wavelength=1)
    np.testing.assert_allclose(ports.beta, original.beta, rtol=1e-10)
    np.testing.assert_allclose(abs(ports.scattering), abs(original.scattering), atol=1e-10)


def test_oblique_patches():
    from OptiFEM.device_physics import planar_apertures

    mesh = fem.box_mesh(size=(0.75, 0.4, 0.65), shape=(4, 3, 6))
    c, s = np.cos(0.36), np.sin(0.36)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    oblique = fem.FunctionSpace(points=mesh.points @ rotation.T, cells=mesh.cells)
    patches = planar_apertures(mesh=oblique)
    assert len(patches) == 6
    faces = [ids for ids, center, area in patches if np.isclose(area, 0.3)]
    result = fem.MaxwellVolume(mesh=oblique, port_faces=faces).ports(wavelength=1)
    np.testing.assert_allclose(np.sum(abs(result.scattering) ** 2, axis=0), 1, atol=1e-9)
