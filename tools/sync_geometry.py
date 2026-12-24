"""Refresh or verify pinned Scientific-Mesh and Scientific-CAD source snapshots."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import tomllib

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--refresh", action="store_true")
refresh = parser.parse_args().refresh
manifest = root / "tools/geometry.json"
pins = {} if refresh else json.loads(manifest.read_text())
for project, module in (("Scientific-Mesh", "tetrahedra"), ("Scientific-CAD", "geometry")):
    destination = root / "OptiFEM/core" / (module + ".py")
    if refresh:
        source = root.parent / project
        package = project.lower().replace("-", "_")
        data = (source / package / "model.py").read_text(encoding="utf-8")
        destination.write_text(data, encoding="utf-8")
        pins[project] = {"version": tomllib.loads((source / "pyproject.toml").read_text())["project"]["version"], "sha256": sha256(data.encode()).hexdigest()}
    elif pins[project]["sha256"] != sha256(destination.read_text(encoding="utf-8").encode()).hexdigest():
        raise SystemExit(f"Refresh {project} using tools/sync_geometry.py --refresh")
if refresh:
    manifest.write_text(json.dumps(pins, indent=2) + chr(10))
