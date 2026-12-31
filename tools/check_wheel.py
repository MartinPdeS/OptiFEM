"""Exercise the installed native wheel and examples in isolated Python processes."""

from pathlib import Path
import argparse
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__)
groups = parser.add_mutually_exclusive_group()
groups.add_argument("--gmsh", action="store_true", help="Run the optional CAD examples instead of the NumPy-only examples.")
groups.add_argument("--extras", action="store_true", help="Run the precision and open-ports examples.")
options = parser.parse_args()
cad_examples = {"bracket_assembly.py", "clearance_mesh.py", "edit_assembly.py", "nested_fiber_precision.py"}
extra_examples = {"hollow_fiber_precision.py", "open_lossy_ports.py"}

subprocess.run([sys.executable, "-I", "-c", "import OptiFEM as f; print(f.__file__, f._native.__file__)"], check=True)

for example in sorted((Path(__file__).resolve().parents[1] / "examples").glob("*.py")):
    if (example.name in cad_examples) != options.gmsh or (example.name in extra_examples) != options.extras:
        continue
    subprocess.run([sys.executable, "-I", "-X", "utf8", str(example)], check=True)
