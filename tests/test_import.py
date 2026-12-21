"""Verify the public package imports and exposes a version."""

from importlib.metadata import distribution
from importlib.util import find_spec
from OptiFEM import __version__


def test_package_import() -> None:
    """Check that the package exposes its release version."""
    assert __version__


def test_solver_distribution() -> None:
    """Keep the editor, web server and their launcher out of the solver."""
    package = distribution("OptiFEM")
    assert "gui" not in package.metadata.get_all("Provides-Extra", [])
    assert not any(entry.name == "OptiFEM" for entry in package.entry_points)
    for module in ("studio", "server", "worker", "assets", "builder", "volume", "_resources"):
        assert find_spec(f"OptiFEM.{module}") is None
