"""Capture each example's embedded Plotly figure after building the docs."""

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
    browser = playwright.chromium.launch(executable_path=args.browser)
    page = browser.new_page(viewport={"width": 756, "height": 416})
    page.route("https://**", lambda route: route.abort())
    for script in scripts:
        name = script.stem
        page.goto((html / "gallery" / script.parent.name / f"{name}.html").as_uri())
        # Select the actual embedded view. Fail if the example gains a
        # second interactive plot without an explicit preview choice.
        frame = page.locator('iframe[src*="_static/interactive/"]')
        if frame.count() != 1:
            raise ValueError(f"Expected one interactive figure in {name}")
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
    browser.close()
