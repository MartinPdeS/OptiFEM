import * as T from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
const names = ["assembly", "component", "sink"];
const requested = new URLSearchParams(location.search).get("model");
const single = names.includes(requested);
if (single) document.body.classList.add("single");
async function display() {
  for (const [i, name] of names.entries()) {
    if (single && name !== requested) continue;
    const script = document.createElement("script");
    script.src = name + ".js";
    await new Promise((resolve, reject) => {
      script.onload = resolve;
      script.onerror = reject;
      document.body.append(script);
    });
    const compressed = Uint8Array.from(atob(window.cadData), (c) => c.charCodeAt(0));
    delete window.cadData;
    script.remove();
    const stream = new Blob([compressed]).stream().pipeThrough(new DecompressionStream("gzip"));
    render(await new Response(stream).json(), i);
  }
}
display().catch(() => {
  document.querySelector("main").insertAdjacentHTML("beforeend", "<p>Preview unavailable. Open the example with WebGL enabled in a current browser.</p>");
});
function render(d, i) {
  const fmt = (n) => n.toLocaleString("en-US");
  const el = document.createElement("article");
  el.innerHTML = '<div class="bar"><em>' + (i === 2 ? "IGES" : "STEP") + "</em><strong>" + d.title + "</strong><small>" + d.file + " \xB7 " + d.solids + " solid" + (d.solids > 1 ? "s" : "") + "</small><aside>" + fmt(d.nodes) + " nodes &nbsp;\xB7&nbsp; " + fmt(d.tetrahedra) + ' tetrahedra</aside><button aria-pressed="false">Cutaway</button><button>Reset</button></div><div class="pair"><div class="pane"><span class="label">IMPORTED CAD</span></div><div class="pane"><span class="label">FINITE ELEMENT MESH</span></div></div>';
  document.querySelector("main").append(el);
  const pos = new T.Float32BufferAttribute(d.coordinates, 3), surface = new T.Float32BufferAttribute(d.xyz, 3);
  const box = new T.Box3().setFromBufferAttribute(pos), center = box.getCenter(new T.Vector3()), size = box.getSize(new T.Vector3()), radius = size.length();
  const views = [], controls = [];
  const direction = new T.Vector3(...[[1, -1.7, 1.25], [1.35, -1.45, 1.25], [1.45, -1.9, 1.55]][i]).normalize();
  let cut = false;
  const colors = [6528986, 7459518, 16103530, 9481712, 5291723, 14258288, 11974891];
  const draw = () => views.forEach((v) => v.renderer.render(v.scene, v.camera));
  for (const [side, pane] of [...el.querySelectorAll(".pane")].entries()) {
    const scene = new T.Scene(), camera = new T.OrthographicCamera(-1, 1, 1, -1, 1e-3, 8 * radius);
    camera.up.set(0, 0, 1);
    camera.position.copy(direction).multiplyScalar(radius * 2);
    camera.lookAt(0, 0, 0);
    const renderer = new T.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
    pane.append(renderer.domElement);
    const group = new T.Group();
    group.position.copy(center).negate();
    scene.add(group);
    const key = new T.DirectionalLight(16775661, 2.1);
    key.position.set(-2, -4, 7);
    scene.add(key);
    const rim = new T.DirectionalLight(12445183, 1.3);
    rim.position.set(1, 3, 3);
    scene.add(rim, new T.HemisphereLight(15004671, 7507116, 1.15));
    const view = { scene, camera, renderer, group, pane };
    views.push(view);
    if (!side) d.parts.forEach((triangles, j) => {
      const g = new T.BufferGeometry();
      g.setAttribute("position", surface);
      g.setIndex(triangles);
      const mat = new T.MeshStandardMaterial({ color: i === 0 ? colors[j % colors.length] : i === 1 ? 6011340 : 15773536, flatShading: true, side: T.DoubleSide, roughness: 0.65, metalness: 0.13 });
      group.add(new T.Mesh(g, mat), new T.LineSegments(new T.EdgesGeometry(g, 28), new T.LineBasicMaterial({ color: 730165, transparent: true, opacity: 0.58 })));
    });
    const control = new OrbitControls(camera, renderer.domElement);
    control.enablePan = false;
    control.minZoom = 0.42;
    control.maxZoom = 9;
    controls.push(control);
    control.addEventListener("change", () => {
      for (const other of views) if (other !== view) {
        other.camera.position.copy(camera.position);
        other.camera.quaternion.copy(camera.quaternion);
        other.camera.zoom = camera.zoom;
        other.camera.updateProjectionMatrix();
      }
      draw();
    });
  }
  const [toggle, reset] = el.querySelectorAll("button");
  function meshView() {
    const group = views[1].group;
    for (const node of [...group.children]) {
      group.remove(node);
      node.geometry.dispose();
      node.material.dispose();
    }
    let faces = d.exterior;
    if (cut) {
      const boundary = /* @__PURE__ */ new Map();
      for (let j = 0; j < d.cells.length; j += 4) {
        const t = d.cells.slice(j, j + 4);
        if (t.reduce((sum, k) => sum + pos.getX(k), 0) > 4 * center.x) continue;
        for (let k = 0; k < 4; k++) {
          const face = t.filter((_, idx) => idx !== k), id = face.slice().sort((a, b) => a - b).join(",");
          if (boundary.has(id)) boundary.delete(id);
          else boundary.set(id, face);
        }
      }
      faces = [...boundary.values()].flat();
    }
    const geo = new T.BufferGeometry();
    geo.setAttribute("position", pos);
    geo.setIndex(faces);
    group.add(new T.Mesh(geo, new T.MeshStandardMaterial({ color: cut ? 16760443 : 6477766, side: T.DoubleSide, flatShading: true, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 })), new T.LineSegments(new T.WireframeGeometry(geo), new T.LineBasicMaterial({ color: 728106, transparent: true, opacity: 0.78 })));
    toggle.setAttribute("aria-pressed", String(cut));
    draw();
  }
  function fit() {
    const basis = new T.Matrix4().lookAt(direction, new T.Vector3(), new T.Vector3(0, 0, 1)).transpose();
    const bounds = new T.Box3(), point = new T.Vector3();
    for (let k = 0; k < pos.count; k++) bounds.expandByPoint(point.fromBufferAttribute(pos, k).sub(center).applyMatrix4(basis));
    for (const { camera, renderer, pane } of views) {
      const w = pane.clientWidth, h = pane.clientHeight, a = w / h;
      const span = Math.max(Math.abs(bounds.min.y), bounds.max.y, -bounds.min.x / a, bounds.max.x / a) * 1.12;
      camera.top = span;
      camera.bottom = -span;
      camera.left = -span * a;
      camera.right = span * a;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
    }
    draw();
  }
  toggle.onclick = () => {
    cut = !cut;
    meshView();
  };
  reset.onclick = () => {
    cut = false;
    controls.forEach((c) => c.reset());
    meshView();
  };
  meshView();
  fit();
  new ResizeObserver(fit).observe(el);
}
