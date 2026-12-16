import { useEffect, useRef } from "react";
import * as T from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { TransformControls } from "three/examples/jsm/controls/TransformControls.js";
import { Volume, Body, VolumeResult, Vec, Contact } from "./solid";
import { boundary, contacts, exterior, materialId } from "./project3";
import { color } from "./model";
import type { Mode } from "./modes";
export type Tool = "select" | "translate" | "scale" | "rotate";
type Props = {
  p: Volume;
  r: VolumeResult | null;
  mode: Mode;
  selected: number;
  hidden: number[];
  light: boolean;
  tool: Tool;
  snap: boolean;
  camera: string;
  revision: number;
  grid: boolean;
  frame: boolean;
  contact: Contact;
  scope: number;
  single: boolean;
  choose: (i: number) => void;
  commit: (i: number, s: Body) => void;
  mark: (value: string | Vec[], append: boolean) => void;
  menu: (i: number, x: number, y: number) => void;
};
const highlight = { terminal: 0xfaa954, ground: 0x44cbbc, sink: 0x599eff };
export function Cad(props: Props) {
  const host = useRef<HTMLDivElement>(null);
  const engine = useRef<T.WebGLRenderer | null>(null);
  useEffect(() => {
    const renderer = new T.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    engine.current = renderer;
    const canvas = renderer.domElement;
    canvas.setAttribute("aria-label", "3D model");
    host.current!.appendChild(canvas);
    return () => {
      renderer.dispose();
      renderer.forceContextLoss();
      canvas.remove();
      engine.current = null;
    };
  }, []);
  const saved = useRef<{ eye: T.Vector3; target: T.Vector3; zoom: number; revision: number; up: T.Vector3; size: number } | null>(
    null,
  );
  const handlers = useRef(props);
  handlers.current = props;
  const { p, r, mode, selected, hidden, tool, snap, light, camera, revision, grid, frame, contact, scope, single } = props;
  useEffect(() => {
    const root = host.current!;
    const renderer = engine.current!;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    const canvas = renderer.domElement;
    const scene = new T.Scene(),
      size = Math.max(...p.size);
    const cam = new T.OrthographicCamera(-1, 1, 1, -1, size * 0.001, size * 100);
    const previous = saved.current;
    const restore = previous && previous.revision === revision && size === previous.size;
    cam.up.set(0, 0, 1);
    if (restore) {
      cam.up.copy(previous.up);
      cam.position.copy(previous.eye);
      cam.zoom = previous.zoom;
    } else {
      if (camera === "z") cam.up.set(0, 1, 0);
      cam.position
        .set(
          ...((camera === "x"
            ? [1, 0, 0]
            : camera === "y"
              ? [0, -1, 0]
              : camera === "z"
                ? [0, 0, 1]
                : [1.26, -1.7, 1.14]) as Vec),
        )
        .normalize()
        .multiplyScalar(size * 5);
    }
    const orbit = new OrbitControls(cam, canvas);
    if (restore) orbit.target.copy(previous.target);
    orbit.minZoom = 0.12;
    orbit.maxZoom = 80;
    orbit.update();
    const draw = () => renderer.render(scene, cam);
    const resize = new ResizeObserver(() => {
      const w = root.clientWidth,
        h = root.clientHeight;
      if (!w || !h) return;
      const span =
        size * Math.max(0.72, (0.82 * h) / w) * (mode === "Physics" && p.physics === "wave" ? 1 + p.pml / p.grid[2] : 1);
      cam.top = span;
      cam.bottom = -span;
      cam.right = (span * w) / h;
      cam.left = -cam.right;
      cam.updateProjectionMatrix();
      renderer.setSize(w, h);
      draw();
    });
    resize.observe(root);
    scene.add(new T.HemisphereLight(0xe4f1ff, 0xb7bdcd, 1.55));
    const sun = new T.DirectionalLight(0xfff4e3, 2.1);
    sun.position.set(-1, -3, 5);
    scene.add(sun);
    const rim = new T.DirectionalLight(0xbde3ff, 1.3);
    rim.position.set(1, 2, 1);
    scene.add(rim);
    const physics = mode === "Physics";
    const wave = p.physics === "wave" || p.physics === "scattering";
    const plane = physics && !wave && scope === -1;
    const editing = mode === "Geometry";
    const objects: T.Mesh[] = [];
    const layers = p.items.filter((s) => s.op === "layer");
    const domain = new T.BoxGeometry(...p.size);
    if (frame || physics || !p.items.length || selected === -1) {
      const box = new T.LineSegments(
        new T.EdgesGeometry(domain),
        new T.LineBasicMaterial({ color: light ? 0x557094 : 0x96bad9, transparent: true, opacity: physics ? 0.64 : 0.32 }),
      );
      scene.add(box);
    }
    if (grid) {
      const floor = new T.GridHelper(size * 1.35, 24, light ? 0x7d8f9e : 0x54718c, light ? 0xa9bbc8 : 0x40536e);
      floor.rotateX(Math.PI / 2);
      floor.position.z = -p.size[2] / 2 - size * 0.002;
      floor.material.transparent = true;
      floor.material.opacity = 0.42;
      scene.add(floor);
    }
    const axes = new T.AxesHelper(size * 0.13);
    axes.position.set(...(p.size.map((v) => -v / 2) as Vec));
    scene.add(axes);
    function fitted(faces: Vec[]) {
      const g = new T.BufferGeometry();
      g.setAttribute(
        "position",
        new T.Float32BufferAttribute(
          faces.flatMap((face) => face.flatMap((i) => r!.points[i])),
          3,
        ),
      );
      g.computeVertexNormals();
      return g;
    }
    const assigned = p.media?.findIndex((m) => m.id === materialId(p, selected));
    const transform = new TransformControls(cam, canvas);
    let dragging = false,
      edited = false;
    p.items.forEach((s, i) => {
      const layer = layers.indexOf(s) + 1;
      const group = layer > 0 && p.items[i + 1] && p.items[i + 1].op !== "layer";
      const operand = layer === 0;
      if (hidden.includes(i) && editing) return;
      const manipulating = editing && selected === i && tool !== "select";
      if (operand && !(editing && selected === i)) return;
      const mid = p.media?.findIndex((m) => m.id === s.medium) ?? i;
      const active = mode === "Materials" ? mid === assigned : editing && selected === i;
      const tint = mode === "Materials" ? color(mid * 2) : color(Math.max(layer - 1, 0) * 2);
      const raw = group && r && !manipulating;
      const [x, y, z] = s.size;
      let g: T.BufferGeometry;
      if (raw) g = fitted(exterior(r, layer));
      else if (s.kind === "sphere") g = new T.SphereGeometry(x / 2, 80, 48);
      else if (s.kind === "cylinder") g = new T.CylinderGeometry(x / 2, x / 2, z, 80).rotateX(Math.PI / 2);
      else if (s.kind === "extrusion")
        g = new T.ExtrudeGeometry(new T.Shape(s.points.map(([u, v]) => new T.Vector2(u * x, v * y))), {
          depth: z,
          bevelEnabled: false,
        }).translate(0, 0, -z / 2);
      else g = new T.BoxGeometry(x, y, z);
      const ghost = operand || (physics && scope > 0) || (mode === "Materials" && !active && selected >= 0);
      const material = new T.MeshStandardMaterial({
        color: active && editing ? 0xffbe66 : tint,
        roughness: 0.5,
        metalness: 0.08,
        side: T.DoubleSide,
        transparent: ghost,
        opacity: ghost ? 0.23 : 1,
        depthWrite: !ghost,
      });
      const solid = new T.Mesh(g, material);
      solid.userData.item = i;
      if (!raw) {
        solid.position.set(...s.center);
        solid.rotation.z = ((s.angle ?? 0) * Math.PI) / 180;
      }
      scene.add(solid);
      objects.push(solid);
      if (s.kind !== "sphere")
        solid.add(
          new T.LineSegments(
            new T.EdgesGeometry(g, 22),
            new T.LineBasicMaterial({
              color: active ? 0xffe6be : 0x14283b,
              transparent: true,
              opacity: ghost ? 0.2 : active ? 0.7 : 0.45,
            }),
          ),
        );
      if (manipulating) {
        transform.setMode(tool);
        transform.setSpace(tool === "translate" ? "world" : "local");
        transform.setSize(0.78);
        transform.showX = transform.showY = tool !== "rotate";
        transform.showZ = true;
        transform.setTranslationSnap(snap ? size / 80 : null);
        transform.setRotationSnap(snap ? Math.PI / 12 : null);
        transform.setScaleSnap(snap ? 0.1 : null);
        transform.attach(solid);
        scene.add(transform.getHelper());
        transform.addEventListener("objectChange", () => {
          const a = transform.axis ?? "";
          if (s.kind === "sphere")
            solid.scale.setScalar(
              Math.max(0.01, a.startsWith("X") ? solid.scale.x : a.startsWith("Y") ? solid.scale.y : solid.scale.z),
            );
          if (s.kind === "cylinder")
            solid.scale.x = solid.scale.y = Math.max(0.01, a.startsWith("Y") ? solid.scale.y : solid.scale.x);
          draw();
        });
        transform.addEventListener("dragging-changed", (e) => {
          dragging = !!e.value;
          orbit.enabled = !dragging;
          if (dragging) {
            edited = true;
            return;
          }
          const next = structuredClone(s);
          next.center = solid.position.toArray().map((v) => +v.toPrecision(8)) as Vec;
          next.size = s.size.map((v, k) => +Math.max(0.001, v * Math.abs(solid.scale.getComponent(k))).toPrecision(8)) as Vec;
          if (tool === "rotate") next.angle = +(((solid.rotation.z * 180) / Math.PI) % 360).toFixed(5);
          handlers.current.commit(i, next);
        });
        transform.addEventListener("change", draw);
      }
    });
    const targets: T.Mesh[] = [];
    const names = ["x_max", "x_min", "y_max", "y_min", "z_max", "z_min"];
    const faceSets = physics && scope >= 0 && r && !wave ? exterior(r, scope) : [];
    if (physics) {
      if (p.physics === "scattering") {
        const [a, e, t] = (p.angles ?? [0, 0, 0]).map((deg) => (deg * Math.PI) / 180);
        const direction = new T.Vector3(Math.cos(a) * Math.cos(e), Math.sin(a) * Math.cos(e), Math.sin(e));
        const polarization = new T.Vector3(-Math.sin(a), Math.cos(a), 0).applyAxisAngle(direction, t);
        const start = direction.clone().multiplyScalar(-size * 0.52);
        scene.add(
          new T.ArrowHelper(direction, start, size * 0.28, 0xf5b35e),
          new T.ArrowHelper(polarization, start, size * 0.22, 0x52d5ef),
        );
      } else if (wave && p.pml) {
        const depth = (p.pml * p.size[2]) / p.grid[2];
        const layer = new T.Mesh(
          new T.BoxGeometry(p.size[0], p.size[1], depth),
          new T.MeshBasicMaterial({ color: 0x5aabdf, transparent: true, opacity: 0.18, depthWrite: false }),
        );
        layer.position.z = (p.size[2] + depth) / 2;
        scene.add(layer);
      }
      names.forEach((name, j) => {
        const axis = Math.floor(j / 2),
          sign = j % 2 ? -1 : 1;
        const key = contacts(p).find((k) => boundary(p, k) === name);
        const active = p.physics === "scattering" ? false : wave ? axis === 2 : !!key;
        if (!plane && !active) return;
        const g = new T.PlaneGeometry(p.size[(axis + 1) % 3], p.size[(axis + 2) % 3]);
        if (axis === 0) {
          g.rotateZ(Math.PI / 2);
          g.rotateY(Math.PI / 2);
        }
        if (axis === 1) {
          g.rotateZ(Math.PI / 2);
          g.rotateX(-Math.PI / 2);
        }
        const side = new T.Mesh(
          g,
          new T.MeshBasicMaterial({
            color: key ? highlight[key] : wave && axis === 2 ? (sign > 0 ? 0x32b5ce : 0xf1a855) : 0x91a6be,
            side: T.DoubleSide,
            transparent: true,
            depthWrite: false,
            opacity: active ? 0.29 : 0.025,
          }),
        );
        side.position.setComponent(axis, (sign * p.size[axis]) / 2);
        side.userData.name = name;
        side.userData.alpha = side.material.opacity;
        scene.add(side);
        if (plane) targets.push(side);
      });
      if (p.physics === "wave")
        scene.add(
          new T.ArrowHelper(
            new T.Vector3(0, 0, 1),
            new T.Vector3(0, 0, -p.size[2] * 0.7),
            size * 0.35,
            0xf5b35e,
            size * 0.08,
            size * 0.05,
          ),
        );
      if (faceSets.length) {
        const pick = new T.Mesh(
          fitted(faceSets),
          new T.MeshBasicMaterial({ color: 0x76acd4, side: T.DoubleSide, transparent: true, opacity: 0.18, depthWrite: false }),
        );
        pick.add(
          new T.LineSegments(
            new T.WireframeGeometry(pick.geometry),
            new T.LineBasicMaterial({ color: 0x7face2, transparent: true, opacity: 0.3 }),
          ),
        );
        scene.add(pick);
        targets.push(pick);
      }
      for (const key of contacts(p)) {
        const patch = boundary(p, key);
        if (typeof patch === "string" || !r || patch.meshId !== r.meshId || patch.faces.some((f) => f.some((i) => !r.points[i])))
          continue;
        scene.add(
          new T.Mesh(
            fitted(patch.faces),
            new T.MeshBasicMaterial({
              color: highlight[key],
              side: T.DoubleSide,
              transparent: true,
              opacity: 0.8,
              depthTest: false,
            }),
          ),
        );
      }
    }
    const ray = new T.Raycaster(),
      mouse = new T.Vector2();
    function hit(e: PointerEvent | MouseEvent) {
      const rect = canvas.getBoundingClientRect();
      mouse.set((2 * (e.clientX - rect.left)) / rect.width - 1, 1 - (2 * (e.clientY - rect.top)) / rect.height);
      ray.setFromCamera(mouse, cam);
      return ray.intersectObjects(physics ? targets : objects, false)[0];
    }
    let down = [0, 0];
    canvas.onpointerdown = (e) => {
      down = [e.clientX, e.clientY];
      edited = false;
    };
    canvas.onpointermove = (e) => {
      if (dragging || e.buttons) return;
      const obj = hit(e)?.object;
      canvas.style.cursor = obj ? "pointer" : "grab";
      for (const o of targets)
        if (o.userData.name) (o.material as T.MeshBasicMaterial).opacity = o === obj ? 0.5 : o.userData.alpha;
      for (const o of objects) (o.material as T.MeshStandardMaterial).emissive.setHex(o === obj ? 0x182737 : 0);
      draw();
    };
    canvas.onclick = (e) => {
      if (edited || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;
      const h = hit(e);
      if (!physics) {
        if (editing || mode === "Materials") handlers.current.choose(h?.object.userData.item ?? -1);
        return;
      }
      if (!h || wave) return;
      if (plane) return handlers.current.mark(h.object.userData.name, false);
      if (!r || h.faceIndex == null) return;
      const face = faceSets[h.faceIndex];
      const normal = h.face!.normal;
      const coplanar = single
        ? [face]
        : faceSets.filter((f) => f.every((j) => Math.abs(normal.dot(new T.Vector3(...r.points[j]).sub(h.point))) < size * 1e-6));
      handlers.current.mark(coplanar, e.shiftKey);
    };
    canvas.oncontextmenu = (e) => {
      e.preventDefault();
      const h = hit(e);
      if (editing && h) handlers.current.menu(h.object.userData.item, e.clientX, e.clientY);
    };
    orbit.addEventListener("change", draw);
    return () => {
      saved.current = {
        eye: cam.position.clone(),
        up: cam.up.clone(),
        zoom: cam.zoom,
        target: orbit.target.clone(),
        revision,
        size,
      };
      resize.disconnect();
      transform.removeEventListener("change", draw);
      transform.detach();
      transform.dispose();
      orbit.dispose();
      scene.traverse((o) => {
        if (o instanceof T.Mesh || o instanceof T.LineSegments) {
          o.geometry.dispose();
          for (const m of Array.isArray(o.material) ? o.material : [o.material]) m.dispose();
        }
      });
      domain.dispose();
      canvas.onpointerdown = canvas.onpointermove = canvas.onclick = canvas.oncontextmenu = null;
    };
  }, [p, r, mode, selected, hidden, tool, snap, light, camera, revision, grid, frame, contact, scope, single]);
  return <div ref={host} className="cad" />;
}
