"""Inventory engine exports referenced by Studio and its device experiments."""

import argparse
import ast
from pathlib import Path
import OptiFEM

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--studio", type=Path, default=Path("../OptiFEM-Studio"))
args = parser.parse_args()
package = args.studio / "optifem_studio"
if not (package / "server.py").is_file():
    parser.error("Choose a Studio checkout with --studio")

references = {name: set() for name in OptiFEM.__all__}
for path in [*package.rglob("*.py"), Path("OptiFEM/laboratory.py")]:
    tree = ast.parse(path.read_text())
    aliases = set()
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            aliases.update(entry.asname or "OptiFEM" for entry in node.names if entry.name == "OptiFEM")
        elif isinstance(node, ast.ImportFrom) and ((node.module or "").split(".")[0] == "OptiFEM" or (node.level and path.parent == Path("OptiFEM"))):
            names.update(entry.name for entry in node.names)
    names.update(node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in aliases)
    for name in names.intersection(references):
        references[name].add(path.name if path.parent == Path("OptiFEM") else str(path.relative_to(package)))
count = sum(bool(paths) for paths in references.values())
lines = [
    "Studio coverage by symbol",
    "-------------------------",
    "",
    f"Studio and its device laboratory directly reference {count} of {len(references)} public engine exports.",
    "This inventory tracks imports and module attributes. A reference can be",
    "an internal implementation detail. An empty entry can still be reached",
    "indirectly through another solver. Result types and low-level building",
    "blocks are included. These counts do not measure feature parity.",
    "",
    "Regenerate from paired checkouts with ``python tools/studio_coverage.py``.",
    "",
    ".. list-table::",
    "   :header-rows: 1",
    "",
    "   * - Public symbol",
    "     - Direct references",
]
for name, paths in sorted(references.items(), key=lambda entry: entry[0].lower()):
    locations = ", ".join(f"``{path}``" for path in sorted(paths)) or "—"
    lines.extend([f"   * - ``{name}``", f"     - {locations}"])
Path("docs/source/_studio_coverage.inc").write_text("\n".join(lines) + "\n")
print(lines[3])
