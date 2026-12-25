"""Exercise the installed native wheel and examples in isolated Python processes."""

from pathlib import Path
import subprocess
import sys

subprocess.run([sys.executable, "-I", "-c", "import OptiFEM as f; print(f.__file__, f._native.__file__)"], check=True)

for example in sorted((Path(__file__).resolve().parents[1] / "examples").glob("*.py")):
    # The Gmsh job runs the CAD example with its optional native dependency.
    if example.name == "clearance_mesh.py":
        continue
    subprocess.run([sys.executable, "-I", "-X", "utf8", str(example)], check=True)
