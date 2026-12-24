"""Exercise the installed native wheel and examples in isolated Python processes."""

from pathlib import Path
import subprocess
import sys

subprocess.run([sys.executable, "-I", "-c", "import OptiFEM as f; print(f.__file__, f._native.__file__)"], check=True)

for example in sorted((Path(__file__).resolve().parents[1] / "examples").glob("*.py")):
    subprocess.run([sys.executable, "-I", "-X", "utf8", str(example)], check=True)
