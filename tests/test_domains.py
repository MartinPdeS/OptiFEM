"""Check domain entry points against the established solver API."""

import numpy as np
import pytest
import OptiFEM
from OptiFEM import electrostatics, electromagnetics, fluidics, photonics, thermal
from OptiFEM.scattering import _incident_basis


@pytest.mark.parametrize("domain", [electrostatics, electromagnetics, fluidics, photonics, thermal])
def test_domain_exports(domain):
    for name in domain.__all__:
        assert getattr(domain, name) is getattr(OptiFEM, name)


@pytest.mark.parametrize("tilt", [-45, 0, 45])
def test_incident_basis(tilt):
    direction, field, major, minor = _incident_basis(direction=[0, 0, 3], polarization=[2, 0, 1], ellipticity=tilt)
    np.testing.assert_allclose([major, minor, direction], np.eye(3))
    np.testing.assert_allclose(np.vdot(field, field), 1)
    np.testing.assert_allclose(field, [np.cos(np.deg2rad(tilt)), 1j * np.sin(np.deg2rad(tilt)), 0])
