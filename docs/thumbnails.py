"""Capture gallery figures and the README CAD comparison after building the docs."""

import argparse
from pathlib import Path
from playwright.sync_api import sync_playwright

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--browser", help="Path to Chrome or Chromium")
parser.add_argument("--example", help="Capture one example by filename stem")
args = parser.parse_args()
docs = Path(__file__).resolve().parent
html = docs.parent / "build" / "docs"
output = docs / "source" / "_static" / "previews"
output.mkdir(parents=True, exist_ok=True)

scripts = sorted((docs / "examples").glob("*/*.py"))
if args.example:
    scripts = [script for script in scripts if script.stem == args.example]
    if not scripts:
        parser.error(f"Unknown example {args.example!r}")

with sync_playwright() as playwright:
    browser = playwright.chromium.launch(executable_path=args.browser, args=["--enable-unsafe-swiftshader"])
    page = browser.new_page(viewport={"width": 756, "height": 416})
    page.route("https://**", lambda route: route.abort())
    for script in scripts:
        name = script.stem
        page.goto((html / "gallery" / script.parent.name / f"{name}.html").as_uri())
        if name.startswith("cad_"):
            frame = page.locator('iframe[src*="_static/cad/"]').first
            page.goto(frame.evaluate("element => element.src"))
            page.locator("canvas").nth(1).wait_for()
            page.screenshot(path=output / f"{name}.png")
            print(f"Captured {name}")
            continue
        # The result appears first. A companion grid can follow the result.
        frame = page.locator('iframe[src*="_static/interactive/"]').first
        page.goto(frame.evaluate("element => element.src"))
        plot = page.locator(".js-plotly-plot")
        plot.wait_for()
        page.evaluate("""async () => {
            const graph = document.querySelector('.js-plotly-plot');
            await Plotly.redraw(graph);
            await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        }""")
        plot.screenshot(path=output / f"{name}.png")
        print(f"Captured {name}")
    if any(script.stem.startswith("cad_") for script in scripts):
        page.set_viewport_size({"width": 1200, "height": 1200})
        page.goto((html / "_static/cad/index.html").as_uri())
        page.locator("canvas").nth(5).wait_for()
        page.screenshot(path=output.parent / "cad-imports.png", full_page=True)
    browser.close()
