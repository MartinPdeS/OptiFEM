"""Optional local Dash workspace and chart checks."""

from unittest.mock import patch
import numpy as np
import pytest
from OptiFEM.studio import main, _simulate, _figures, create_app


def test_local_dashboard():
    """Request the layout and compare the probe and raster data."""
    pytest.importorskip("dash", minversion="4")
    client = create_app().server.test_client()
    assert client.get("/").status_code == 200
    assert b"Mode explorer" in client.get("/_dash-layout").data
    modes, cavity = _simulate(preset="Silicon strip", width=0.5, height=0.22, gap=0, core=3.48, cladding=1.44, target=2.5, resolution=16, count=1, wavelength=1550, order=2, symmetry="Ex parity")
    field, profile, title = _figures(modes=modes, cavity=cavity, number=0, quantity="Ex", part="Real", overlays=["Mesh"])
    assert len(field.data) == 2 and "Horizontal cut" in title
    image = field.data[0].z
    np.testing.assert_allclose(profile.data[0].y, image[np.nanargmax(abs(image)) // len(field.data[0].x)], equal_nan=True)


def test_cavity_preset():
    """Check that the plotted port excitation conserves incident power."""
    modes, cavity = _simulate(preset="EME cavity", width=2, height=1.2, gap=3, core=2, cladding=1.45, target=1.96, resolution=12, count=1, wavelength=1550, order=2, symmetry="Full domain")
    lengths, transmission, reflection, mismatch = cavity
    assert lengths[-1] == 3 and mismatch < 1e-5 and len(modes.effective_indices) == 1
    np.testing.assert_allclose(transmission + reflection, 1, rtol=0, atol=1e-10)


@pytest.mark.parametrize(("arguments", "port"), [([], 8050), (["--port", "8051"], 8051)])
def test_studio_command(arguments, port):
    """Keep the CLI on the loopback interface even with a custom port."""
    with patch("sys.argv", ["OptiFEM", *arguments]), patch("OptiFEM.studio.create_app") as create:
        main()
        create.return_value.run.assert_called_once_with(host="127.0.0.1", port=port, debug=False)
