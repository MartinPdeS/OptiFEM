"""Generate offline example thumbnails from the same models the editor loads."""

import base64
import io
import json
from pathlib import Path
import subprocess
import matplotlib
import matplotlib.tri
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image, ImageDraw
from OptiFEM.builder import calculate
from OptiFEM.studio import _simulate

if __name__ == "__main__":
    bundle = subprocess.check_output(
        [
            "node_modules/.bin/esbuild",
            "src/catalog.ts",
            "--bundle",
            "--platform=node",
            "--format=cjs",
        ],
        text=True,
    )
    models = json.loads(
        subprocess.check_output(
            ["node"],
            input=bundle
            + '\nconsole.log(JSON.stringify(catalog.map(([name])=>name==="EME cavity"?null:project(name))))',
            text=True,
        )
    )
    images = {}
    captions = {}
    for model in models:
        if model is None:
            name = "EME cavity"
            captions[name] = "Port powers"
            _, (lengths, transmission, reflection, _) = _simulate(
                preset=name,
                width=2,
                height=1.2,
                gap=3,
                core=2,
                cladding=1.45,
                target=1.96,
                resolution=12,
                count=1,
                wavelength=1550,
                order=2,
                symmetry="Full domain",
            )
            image = Image.new("RGB", (960, 400), "#101f35")
            for signal, color in [(transmission, "#56caff"), (reflection, "#ffb466")]:
                ImageDraw.Draw(image).line(
                    [
                        (float(x * 300 + 30), float(355 - 310 * y))
                        for x, y in zip(lengths, signal[:, 0])
                    ],
                    fill=color,
                    width=6,
                )
        else:
            name = model["name"]
            data = calculate(project=model, solve=True)
            physics = model["physics"]
            if name == "Current bottleneck":
                quantity = "Joule heating"
            elif physics["heat"]:
                quantity = "Temperature"
            elif physics["electric"] != "off":
                quantity = "Electric field"
            else:
                quantity = "Mode 1 · |E|²"
            field = next(f for f in data["fields"] if f["name"] == quantity)
            captions[name] = "Mode intensity" if "|E|" in quantity else quantity
            values = np.array(field["values"])
            assert np.isfinite(values).all() and np.ptp(values) > 0
            print(name, field["name"], values.min(), values.max(), flush=True)
            mesh = matplotlib.tri.Triangulation(
                *np.array(data["points"]).T, triangles=data["cells"]
            )
            # Equal scale on both axes. Optical thumbnails crop to the core.
            width = {
                "Air-hole fiber": 18,
                "Graded-index fiber": 24,
                "Trench-assisted fiber": 28,
                "Elliptical fiber": 26,
                "Nitride at 780 nm": 2.4,
                "Lossy overlay": 1.8,
                "Trapezoidal strip": 1.8,
                "Rib waveguide": 2.2,
                "Step-index fiber": 34,
                "Twin-core fiber": 30,
                "Ring-core fiber": 32,
                "Silicon strip": 1.55,
                "Slot waveguide": 1.75,
                "Directional coupler": 2.4,
            }.get(name, model["w"])
            cells = mesh.get_trifinder()(
                *np.meshgrid(
                    np.linspace(-0.499, 0.499, 960) * width,
                    np.linspace(0.207, -0.207, 400) * width,
                )
            )
            palette = matplotlib.colors.LinearSegmentedColormap.from_list(
                "intensity",
                ["#0c182c", "#153c78", "#2271b5", "#20bdcd", "#bcf2cf", "#fffaae"],
            )
            if field["name"] in ("Temperature", "Electric field", "Joule heating"):
                palette = matplotlib.colormaps[
                    "inferno" if field["name"] == "Temperature" else "magma"
                ]
            relative = (values - values.min()) / np.ptp(values)
            pixels = palette(relative[cells], bytes=True)[:, :, :3].copy()
            pixels[cells < 0] = [15, 24, 39]
            image = Image.fromarray(pixels)
        buffer = io.BytesIO()
        image.resize((480, 200), Image.Resampling.LANCZOS).save(
            buffer, format="WEBP", quality=90
        )
        images[name] = (
            "data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode()
        )
    # Use Studio's own tetrahedral slicer and region-aware projection.
    geometry = subprocess.check_output(
        [
            "node_modules/.bin/esbuild",
            "src/solid.ts",
            "--bundle",
            "--platform=node",
            "--format=cjs",
        ],
        text=True,
    )
    volumes = json.loads(
        subprocess.check_output(
            ["node"],
            input=geometry + "\nconsole.log(JSON.stringify(examples.map(preset)))",
            text=True,
        )
    )
    slicer = (
        subprocess.check_output(
            [
                "node_modules/.bin/esbuild",
                "src/tetra.ts",
                "--bundle",
                "--platform=node",
                "--format=cjs",
            ],
            text=True,
        )
        + """
    const {mesh,field,axis}=JSON.parse(require("fs").readFileSync(0,"utf8"));
    const projected=field && displayField(mesh,field,field.quadratic?"quadratic":"material");
    const cut=section(mesh,field?.values??[],axis,0,false,[],projected?.corner);
    console.log(JSON.stringify([cut.vertices,cut.triangles,cut.intensity]));
    """
    )
    for model in volumes:
        name = model["name"]
        quantity = {
            "heat": "Temperature",
            "joule": "Current density",
            "static": "Electric field",
            "current": "Current density",
            "scattering": "|E scattered|",
            "wave": "Re Ey" if name == "Empty TEM guide" else "|E|",
        }[model["physics"]]
        blank = name == "Blank volume"
        data = calculate(project=model, solve=not blank)
        field = (
            None if blank else next(f for f in data["fields"] if f["name"] == quantity)
        )
        axis = 2 if model["physics"] in ("joule", "static", "scattering") or blank else 1
        horizontal, vertical = (2, 0) if model["physics"] == "wave" else (0, 3 - axis)
        mesh = {key: data[key] for key in ("points", "cells", "volumes", "labels", "sampleIds") if key in data}
        vertices, triangles, intensity = json.loads(
            subprocess.check_output(
                ["node", "-e", slicer],
                input=json.dumps(dict(mesh=mesh, field=field, axis=axis)),
                text=True,
            )
        )
        x, y = np.asarray(vertices)[:, [horizontal, vertical]].T
        figure = Figure(figsize=(9.6, 4), dpi=100, facecolor="#101f35")
        canvas = FigureCanvasAgg(figure)
        axes = figure.add_axes([0, 0, 1, 1])
        axes.set_axis_off()
        axes.set_aspect("equal", adjustable="box")
        width = model["size"][horizontal]
        axes.set_xlim(-width / 2, width / 2)
        axes.set_ylim(-width / 4.8, width / 4.8)
        if blank:
            axes.triplot(x, y, triangles, color="#5889b1", linewidth=0.8)
        else:
            assert np.isfinite(intensity).all() and np.ptp(intensity) > 0
            colors = {
                "Temperature": "inferno",
                "Re Ey": "RdBu_r",
                "Electric field": "magma",
            }
            axes.tripcolor(
                x,
                y,
                triangles,
                intensity,
                shading="gouraud",
                cmap=colors.get(quantity, "viridis"),
            )
        canvas.draw()
        image = Image.fromarray(np.asarray(canvas.buffer_rgba())[:, :, :3])
        buffer = io.BytesIO()
        image.resize((480, 200), Image.Resampling.LANCZOS).save(
            buffer, format="WEBP", quality=90
        )
        images[name] = (
            "data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode()
        )
        captions[name] = "Mesh" if blank else quantity
        print(name, captions[name], flush=True)

    Path("src/previews.ts").write_text(
        "// Generated by previews.py\nexport const previews: Record<string,string> = "
        + json.dumps(images, indent=2)
        + ";\nexport const captions: Record<string,string> = "
        + json.dumps(captions, indent=2)
        + ";\n"
    )
