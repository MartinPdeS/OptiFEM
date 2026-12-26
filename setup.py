"""Build the native library and Python bindings without network access."""

from pathlib import Path
from zipfile import ZipFile
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup


class NativeBuild(build_ext):
    """Unpack the pinned header distributions into the temporary build tree."""

    def build_extensions(self):
        """Use the same vendored dependencies as the standalone CMake target."""
        destination = Path(self.build_temp).resolve() / "headers"
        for name in ("eigen-3.4.0", "spectra-1.1.0"):
            with ZipFile(Path("third_party") / f"{name}.zip") as archive:
                archive.extractall(destination)
        for extension in self.extensions:
            extension.include_dirs.extend([str(destination), str(destination / "include")])
        super().build_extensions()


setup(
    cmdclass={"build_ext": NativeBuild},
    ext_modules=[
        Pybind11Extension(
            "OptiFEM._native",
            ["cpp/steady.cpp", "cpp/edges.cpp", "cpp/maxwell.cpp", "cpp/assembly.cpp", "cpp/operators.cpp", "cpp/iterative.cpp", "cpp/lu.cpp", "cpp/bindings.cpp", "cpp/mesh.cpp", "cpp/sample.cpp", "cpp/adapt.cpp", "cpp/optimize.cpp", "cpp/geometry.cpp", "cpp/indicators.cpp", "cpp/solvers.cpp"],
            depends=["cpp/planar.hpp", "cpp/optifem.hpp", "cpp/adapt.hpp", "cpp/maxwell.hpp"],
            define_macros=[("EIGEN_MPL2_ONLY", "1")],
            cxx_std=17,
        )
    ],
)
