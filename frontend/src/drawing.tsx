import { useLayoutEffect, useRef } from "react";
import {
  Project,
  Shape,
  Selection,
  Point,
  Tool,
  View,
  Result,
  Kind,
  item,
  tidyShape,
  clamp,
  numeric,
  color,
  title,
} from "./model";

type Props = {
  project: Project;
  selected: Selection;
  tool: Tool;
  view: View;
  data: Result | null;
  fieldIndex: number;
  point: Point | null;
  vertical: boolean;
  showMesh: boolean;
  snap: boolean;
  zoom: number;
  active: boolean;
  busy: boolean;
  light: boolean;
  commit: (p: Project, index: number) => void;
  select: (key: Selection) => void;
  probe: (point: Point) => void;
  message: (text: string) => void;
  cancel: () => void;
};
type Drag = { x: number; y: number; pan?: boolean; kind?: Kind; original?: Shape; corner?: Point; draft?: Shape };
export function Drawing(props: Props) {
  const node = useRef<HTMLCanvasElement>(null),
    coords = useRef<HTMLSpanElement>(null);
  const pan = useRef<Point>([0, 0]),
    polygon = useRef<Point[]>([]);
  useLayoutEffect(() => {
    if (!props.active) return;
    const canvas = node.current!,
      ctx = canvas.getContext("2d")!;
    const { tool, view, data: modelData, fieldIndex, point, vertical, showMesh, snap, zoom, busy, probe, message } = props;
    // Pointer moves edit a private draft. Commit just one undo entry on release.
    const p = structuredClone(props.project);
    let selected = props.selected;
    if (tool !== "polygon") polygon.current = [];
    const vertices = polygon.current;
    let [panX, panY] = pan.current;
    let drag: Drag | null = null,
      width = 0,
      height = 0,
      scale = 1,
      cx = 0,
      cy = 0;
    const copy = structuredClone,
      round = (v: number) => +v.toFixed(7);
    const inDomain = ([x, y]: Point) => Math.abs(x) <= p.w / 2 && Math.abs(y) <= p.h / 2;
    const shape = () => (typeof selected === "number" ? p.items[selected] : undefined);
    function add(s: Shape) {
      if (p.items.length >= 24) return message("Use up to 24 shapes.");
      p.items.push(tidyShape(p, s));
      vertices.length = 0;
      props.commit(p, p.items.length - 1);
    }
    const px = (x: number) => cx + x * scale,
      py = (y: number) => cy - y * scale;
    function position(e: PointerEvent): Point {
      const bounds = canvas.getBoundingClientRect();
      const pos: Point = [(e.clientX - bounds.left - cx) / scale, (cy - e.clientY + bounds.top) / scale];
      if (!snap || e.altKey || view !== "design" || (!drag && tool === "select")) return pos;
      const spacing = gridStep() / 5;
      return pos.map((x) => Math.round(x / spacing) * spacing) as Point;
    }
    function gridStep() {
      const step0 = 72 / scale,
        unit = 10 ** Math.floor(Math.log10(step0));
      return [1, 2, 5, 10].find((a) => a * unit >= step0)! * unit;
    }
    function path(s: Shape) {
      const g = new Path2D(),
        x = px(s.x),
        y = py(s.y),
        w = s.w * scale,
        h = s.h * scale;
      if (s.kind === "rectangle") g.rect(x - w / 2, y - h / 2, w, h);
      else if (s.kind === "polygon") {
        for (const [a, b] of s.points) g.lineTo(x + a * w, y - b * h);
        g.closePath();
      } else g.ellipse(x, y, w / 2, h / 2, 0, 0, 2 * Math.PI);
      return g;
    }
    function corners(s: Shape): Point[] {
      return [
        [-1, -1],
        [1, -1],
        [1, 1],
        [-1, 1],
      ].map(([a, b]) => [s.x + (a * s.w) / 2, s.y + (b * s.h) / 2]);
    }
    function segment(x: number, y: number, u: number, v: number) {
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(u, v);
      ctx.stroke();
    }
    function paintLayers() {
      // Compose each Boolean group on a transparent surface before stacking it.
      const temp = document.createElement("canvas");
      temp.width = canvas.width;
      temp.height = canvas.height;
      const brush = temp.getContext("2d")!;
      brush.setTransform(ctx.getTransform());
      for (let i = 0; i < p.items.length; i++) {
        const s = p.items[i];
        if (s.op === "layer") {
          if (i) ctx.drawImage(temp, 0, 0, width, height);
          brush.clearRect(0, 0, width, height);
          brush.fillStyle = color(i);
        }
        brush.globalCompositeOperation = (
          {
            layer: "source-over",
            union: "source-over",
            subtract: "destination-out",
            intersect: "destination-in",
          } as const
        )[s.op];
        brush.fill(path(s));
      }
      ctx.drawImage(temp, 0, 0, width, height);
    }
    const colors = ["#171b46", "#344ea1", "#4a80ac", "#209e99", "#56bc79", "#b1d851", "#fff495"];
    function shade(t: number) {
      const u = clamp(t, 0, 1) * (colors.length - 1),
        i = Math.min(Math.floor(u), colors.length - 2);
      return (
        "rgb(" +
        [1, 3, 5]
          .map((k) =>
            Math.round(
              parseInt(colors[i].slice(k, k + 2), 16) * (1 - u + i) + parseInt(colors[i + 1].slice(k, k + 2), 16) * (u - i),
            ),
          )
          .join(",") +
        ")"
      );
    }
    function paintMesh() {
      if (!modelData) return;
      const field = view === "result" ? modelData.fields[fieldIndex] : null;
      const low = field ? Math.min(...field.values) : 0,
        high = field ? Math.max(...field.values) : 1;
      const points = modelData.points.map(([x, y]): Point => [px(x), py(y)]);
      ctx.lineWidth = 0.6;
      modelData.cells.forEach(([a, b, c], i) => {
        const id = modelData.labels[i];
        ctx.fillStyle = field
          ? shade(high === low ? 0.5 : (field.values[i] - low) / (high - low))
          : id
            ? color(id - 1)
            : "#283b50";
        ctx.strokeStyle = field && !showMesh ? ctx.fillStyle : "rgba(181,212,237,.6)";
        ctx.beginPath();
        ctx.moveTo(...points[a]);
        ctx.lineTo(...points[b]);
        ctx.lineTo(...points[c]);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      });
      if (field) {
        ctx.strokeStyle = "rgba(255,255,255,.7)";
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 5]);
        const x = px(point?.[0] ?? 0),
          y = py(point?.[1] ?? 0);
        if (vertical) segment(x, py(-p.h / 2), x, py(p.h / 2));
        else segment(px(-p.w / 2), y, px(p.w / 2), y);
        ctx.setLineDash([]);
      }
      if (point && field) {
        ctx.strokeStyle = "white";
        ctx.lineWidth = 1.5;
        segment(px(point[0]) - 8, py(point[1]), px(point[0]) + 8, py(point[1]));
        segment(px(point[0]), py(point[1]) - 8, px(point[0]), py(point[1]) + 8);
      }
    }
    function draw() {
      const ratio = window.devicePixelRatio || 1;
      width = canvas.clientWidth;
      height = canvas.clientHeight;
      if (width < 1 || height < 1) return;
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      const css = getComputedStyle(document.documentElement);
      const ink = (token: string) => css.getPropertyValue("--" + token).trim();
      const results = view === "result";
      if (zoom === 1 && tool !== "pan") {
        pan.current = [0, 0];
        panX = 0;
        panY = 0;
      }
      cx = width / 2 + 6 + panX;
      cy = height / 2 - (results ? 22 : 0) + panY;
      scale = Math.min((width - 86) / p.w, (height - (results ? 120 : 82)) / p.h) * zoom;
      scale = Math.max(0.0001, scale);
      const left = px(-p.w / 2),
        top = py(p.h / 2),
        w = p.w * scale,
        h = p.h * scale;
      const step = gridStep();
      ctx.fillStyle = ink("area");
      ctx.fillRect(left, top, w, h);
      ctx.font = "11px ui-monospace, Menlo, monospace";
      ctx.fillStyle = ink("mute");
      ctx.save();
      ctx.beginPath();
      ctx.rect(left, top, w, h);
      ctx.clip();
      ctx.strokeStyle = ink("grid");
      ctx.lineWidth = 0.6;
      for (let i = -Math.floor((w / (2 * step * scale)) * 5); i <= Math.floor((w / (2 * step * scale)) * 5); i++) {
        const x = px((i * step) / 5);
        ctx.globalAlpha = i % 5 === 0 ? 1 : 0.46;
        segment(x, top, x, top + h);
      }
      for (let i = -Math.floor((h / (2 * step * scale)) * 5); i <= Math.floor((h / (2 * step * scale)) * 5); i++) {
        const y = py((i * step) / 5);
        ctx.globalAlpha = i % 5 === 0 ? 1 : 0.46;
        segment(left, y, left + w, y);
      }
      ctx.globalAlpha = 1;
      ctx.strokeStyle = ink("axis");
      ctx.setLineDash([5, 4]);
      segment(cx, top, cx, top + h);
      segment(left, cy, left + w, cy);
      ctx.setLineDash([]);
      if (view === "design") paintLayers();
      else paintMesh();
      ctx.restore();
      ctx.strokeStyle = ink("axis");
      ctx.lineWidth = 1;
      ctx.strokeRect(left, top, w, h);
      ctx.textAlign = "center";
      for (let i = -Math.floor(p.w / 2 / step); i <= Math.floor(p.w / 2 / step); i++)
        ctx.fillText(numeric(i * step), px(i * step), top + h + 17);
      ctx.textAlign = "right";
      for (let i = -Math.floor(p.h / 2 / step); i <= Math.floor(p.h / 2 / step); i++)
        ctx.fillText(numeric(i * step), left - 7, py(i * step) + 4);
      ctx.textAlign = "center";
      ctx.fillText("x (µm)", cx, top + h + 34);
      ctx.textAlign = "left";
      ctx.fillText("y (µm)", left, top - 12);
      ctx.textAlign = "right";
      ctx.fillText(p.w + " × " + p.h + " µm", left + w, top - 12);
      if (view === "design" && shape()) {
        const s = shape()!;
        ctx.strokeStyle = ink("blue");
        ctx.lineWidth = 1.5;
        ctx.stroke(path(s));
        ctx.setLineDash([4, 3]);
        ctx.lineWidth = 1;
        ctx.strokeRect(px(s.x - s.w / 2), py(s.y + s.h / 2), s.w * scale, s.h * scale);
        ctx.setLineDash([]);
        for (const [x, y] of corners(s)) {
          ctx.fillStyle = ink("panel");
          ctx.fillRect(px(x) - 4, py(y) - 4, 8, 8);
          ctx.strokeRect(px(x) - 4, py(y) - 4, 8, 8);
        }
      }
      if (view === "design" && drag?.draft) {
        ctx.fillStyle = "#5aa9f577";
        ctx.fill(path(drag.draft));
        ctx.strokeStyle = ink("blue");
        ctx.stroke(path(drag.draft));
      }
      if (vertices.length) {
        ctx.strokeStyle = ink("blue");
        ctx.beginPath();
        for (const [x, y] of vertices) ctx.lineTo(px(x), py(y));
        ctx.stroke();
        for (const [x, y] of vertices) {
          ctx.fillStyle = ink("blue");
          ctx.fillRect(px(x) - 4, py(y) - 4, 8, 8);
        }
      }
      if (results && modelData) {
        const field = modelData.fields[fieldIndex],
          lo = Math.min(...field.values),
          hi = Math.max(...field.values);
        const grad = ctx.createLinearGradient(46, 0, width - 46, 0);
        colors.forEach((v, i) => grad.addColorStop(i / (colors.length - 1), v));
        ctx.fillStyle = lo === hi ? shade(0.5) : grad;
        ctx.fillRect(46, height - 31, width - 92, 8);
        ctx.fillStyle = ink("mute");
        ctx.textAlign = "left";
        ctx.fillText(numeric(lo), 46, height - 6);
        ctx.textAlign = "right";
        ctx.fillText(numeric(hi), width - 46, height - 6);
        ctx.textAlign = "center";
        ctx.fillText(field.unit, width / 2, height - 6);
      }
      if (view === "design" && (selected === "boundary" || selected === "physics")) {
        const edges = [
          [left, top, left, top + h],
          [left + w, top, left + w, top + h],
          [left, top + h, left + w, top + h],
          [left, top, left + w, top],
        ];
        ctx.font = "11px ui-monospace,Menlo,monospace";
        edges.forEach(([a, b, c, d], i) => {
          const labels = [];
          for (const key of ["electric", "heat"] as const) {
            if (key === "heat" ? !p.physics.heat : p.physics.electric === "off") continue;
            const condition = p.bc[key][i];
            if (condition.type === "fixed") labels.push(condition.value + (key === "heat" ? " K" : " V"));
            else if (condition.type !== "free") labels.push(title(condition.type));
          }
          if (!labels.length) return;
          ctx.strokeStyle = ctx.fillStyle = ink("blue");
          ctx.lineWidth = 3;
          segment(a, b, c, d);
          ctx.textAlign = i === 0 ? "left" : i === 1 ? "right" : "center";
          ctx.fillText(labels.join(" / "), (a + c) / 2 + (i === 0 ? 8 : i === 1 ? -8 : 0), (b + d) / 2 + (i === 2 ? -8 : 16));
        });
      }
      if (view === "design" && (shape() || drag?.draft)) {
        const obj = (drag?.draft ?? shape())!;
        const y = py(obj.y + obj.h / 2) - 14;
        const x = px(obj.x),
          half = (obj.w * scale) / 2;
        ctx.textAlign = "center";
        ctx.font = "11px ui-monospace,Menlo,monospace";
        ctx.fillStyle = ctx.strokeStyle = ink("blue");
        ctx.lineWidth = 1;
        if (half > 21 && y > 20) {
          segment(x - half, y, x + half, y);
          segment(x - half, y - 4, x - half, y + 4);
          segment(x + half, y - 4, x + half, y + 4);
          ctx.fillText(numeric(obj.w) + " µm", x, y - 6);
        }
        if (obj.h * scale > 24 && x + half + 57 < width) {
          ctx.textAlign = "left";
          ctx.fillText(numeric(obj.h) + " µm", x + half + 10, py(obj.y) + 4);
        }
      }
      canvas.style.cursor = tool === "pan" ? "grab" : tool === "select" && view === "design" ? "default" : "crosshair";
    }
    function finishPolygon() {
      if (vertices.length < 3) return message("Place at least three vertices.");
      const xs = vertices.map((v) => v[0]),
        ys = vertices.map((v) => v[1]);
      const w = Math.max(...xs) - Math.min(...xs),
        h = Math.max(...ys) - Math.min(...ys);
      const x = Math.min(...xs) + w / 2,
        y = Math.min(...ys) + h / 2;
      if (!w || !h) return message("The polygon needs a nonzero area.");
      const sides = vertices
        .map(([ax, ay], i) => {
          const [bx, by] = vertices[(i + 1) % vertices.length];
          return vertices.map(([u, v]) => (bx - ax) * (v - ay) - (by - ay) * (u - ax));
        })
        .flat();
      if (Math.min(...sides) < -1e-12 && Math.max(...sides) > 1e-12)
        return message("Use a convex polygon in perimeter order. Backspace removes a vertex.");
      add(
        item(
          p,
          "polygon",
          x,
          y,
          w,
          h,
          vertices.map(([u, v]) => [(u - x) / w, (v - y) / h]),
        ),
      );
    }
    canvas.onpointerdown = (e) => {
      if (tool === "pan" || (zoom > 1 && (e.button === 1 || e.shiftKey))) {
        canvas.setPointerCapture(e.pointerId);
        drag = { pan: true, x: e.clientX - panX, y: e.clientY - panY };
        return;
      }
      if (e.button !== 0 || busy) return;
      const [x, y] = position(e);
      if (view === "result") {
        if (inDomain([x, y])) probe([x, y]);
        return;
      }
      if (view !== "design") return;
      if (tool === "polygon") {
        if (!inDomain([x, y])) return;
        if (vertices.length >= 3 && Math.hypot(vertices[0][0] - x, vertices[0][1] - y) * scale < 12) return finishPolygon();
        vertices.push([round(x), round(y)]);
        if (vertices.length === 16) finishPolygon();
        draw();
        return;
      }
      if (tool !== "select" && !inDomain([x, y])) return;
      canvas.setPointerCapture(e.pointerId);
      if (tool !== "select") {
        drag = { x, y, kind: tool };
        return;
      }
      if (shape()) {
        const v = corners(shape()!),
          index = v.findIndex(([a, b]) => Math.hypot(a - x, b - y) * scale < 11);
        if (index !== -1) {
          drag = { x, y, corner: v[(index + 2) % 4], original: copy(shape()) };
          return;
        }
      }
      const coords = canvas.getBoundingClientRect();
      const index = p.items.findLastIndex((s) =>
        ctx.isPointInPath(path(s), (e.clientX - coords.left) * devicePixelRatio, (e.clientY - coords.top) * devicePixelRatio),
      );
      selected = index < 0 ? "domain" : index;
      if (index < 0) props.select("domain");
      if (shape()) {
        const grid = gridStep() / 5;
        drag = {
          x: snap && !e.altKey ? Math.round(x / grid) * grid : x,
          y: snap && !e.altKey ? Math.round(y / grid) * grid : y,
          original: copy(shape()),
        };
      }
    };
    function box(a: number, b: number, x: number, y: number, kind: Kind) {
      let w = Math.abs(x - a),
        h = Math.abs(y - b);
      if (kind === "circle") w = h = Math.min(w, h);
      return { x: a + (Math.sign(x - a) * w) / 2, y: b + (Math.sign(y - b) * h) / 2, w, h };
    }
    canvas.onpointermove = (e) => {
      const location = position(e);
      coords.current!.textContent = location.map((v) => v.toFixed(3)).join(", ") + " µm";
      if (!drag) return;
      if (drag.pan) {
        panX = clamp(e.clientX - drag.x, (-p.w * scale) / 2, (p.w * scale) / 2);
        panY = clamp(e.clientY - drag.y, (-p.h * scale) / 2, (p.h * scale) / 2);
        draw();
        return;
      }
      const x = clamp(location[0], -p.w / 2, p.w / 2),
        y = clamp(location[1], -p.h / 2, p.h / 2);
      if (drag.kind) {
        drag.draft = { ...item(p, drag.kind, 0, 0, 1, 1), ...box(drag.x, drag.y, x, y, drag.kind) };
      } else {
        const s = drag.original!;
        if (drag.corner) {
          const dimensions = box(...drag.corner, x, y, s.kind);
          if (Math.min(dimensions.w, dimensions.h) * scale >= 4) Object.assign(shape()!, dimensions);
        } else {
          shape()!.x = clamp(s.x + x - drag.x, (s.w - p.w) / 2, (p.w - s.w) / 2);
          shape()!.y = clamp(s.y + y - drag.y, (s.h - p.h) / 2, (p.h - s.h) / 2);
        }
      }
      draw();
    };
    canvas.onpointerup = (e) => {
      if (!drag) return;
      const movement = drag;
      drag = null;
      if (movement.pan) {
        pan.current = [panX, panY];
        return;
      }
      if (movement.kind) {
        let s = movement.draft;
        if (!s || Math.min(s.w, s.h) * scale < 3) {
          const w = Math.min(p.w, p.h) * 0.22,
            h = movement.kind === "circle" ? w : w * 0.55;
          s = {
            ...item(p, movement.kind, 0, 0, 1, 1),
            x: clamp(movement.x, (w - p.w) / 2, (p.w - w) / 2),
            y: clamp(movement.y, (h - p.h) / 2, (p.h - h) / 2),
            w,
            h,
          };
        }
        add(item(p, movement.kind, s.x, s.y, s.w, s.h));
      } else if (typeof selected === "number") {
        if (JSON.stringify(movement.original) !== JSON.stringify(shape())) {
          p.items[selected] = tidyShape(p, shape()!);
          props.commit(p, selected);
        } else props.select(selected);
      }
    };
    canvas.onpointercancel = () => {
      if (drag?.original && typeof selected === "number") p.items[selected] = drag.original;
      drag = null;
      draw();
    };
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.matches("input,textarea,select")) return;
      if (e.key === "Escape") {
        vertices.length = 0;
        props.cancel();
        draw();
      }
      if (tool === "polygon" && vertices.length) {
        if (e.key === "Enter") {
          e.preventDefault();
          finishPolygon();
        }
        if (e.key === "Backspace") {
          e.preventDefault();
          vertices.pop();
          draw();
        }
      }
    };
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    window.addEventListener("keydown", key);
    draw();
    return () => {
      observer.disconnect();
      window.removeEventListener("keydown", key);
      canvas.onpointerdown = canvas.onpointermove = canvas.onpointerup = canvas.onpointercancel = null;
    };
  }, [props]);
  return (
    <>
      <canvas ref={node} aria-label="Cross section in micrometers" id={props.active ? "canvas" : undefined} tabIndex={0} />
      <span ref={coords} className="coords" />
    </>
  );
}
