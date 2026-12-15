"""Verify the public package imports and exposes a version."""

from OptiFEM import __version__


def test_package_import() -> None:
    """Check that the package exposes its release version."""
    assert __version__
