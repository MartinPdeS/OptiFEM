import { Palette, palettes, cellAt } from "./analysis";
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
  ids: number[];
  pick: (ids: number[], append: boolean) => void;
  edge: (index: number) => void;
  inspect: (index: number) => void;
  menu: (x: number, y: number) => void;
  measure: boolean;
  distance: (s: string) => void;
  editDimension: (key: "w" | "h") => void;
  face: number;
  reference: boolean;
  paired: boolean;
  palette: Palette;
  low: number;
  high: number;
  log: boolean;
  labels: boolean;
  grid: boolean;
  outlines: boolean;
  zoomTo: (v: number) => void;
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
    let boxStart: Point | null = null,
      end: Point | null = null,
      rotation = false,
      align: Point | null = null;
    let moving: number[] = [],
      hover = -1;
    const hit = (e: MouseEvent) => {
      const r = canvas.getBoundingClientRect();
      return p.items.findLastIndex(
        (s) =>
          !s.hidden &&
          ctx.isPointInPath(path(s), (e.clientX - r.left) * devicePixelRatio, (e.clientY - r.top) * devicePixelRatio),
      );
    };
    const group = (id: number) => p.items.flatMap((s, i) => (i === id || (s.group && s.group === p.items[id]?.group) ? [i] : []));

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
      let invisible = false;
      for (let i = 0; i < p.items.length; i++) {
        const s = p.items[i];
        if (s.op === "layer") {
          if (i) ctx.drawImage(temp, 0, 0, width, height);
          brush.clearRect(0, 0, width, height);
          brush.fillStyle = color(i);
        }
        if (s.op === "layer") invisible = !!s.hidden;
        if (invisible || s.hidden) continue;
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
    const colors = palettes[props.palette];
    const { low, high, log } = props;
    const floor = log ? Math.max(low, high * 1e-6) : low;
    const normalize = (v: number) =>
      high === low ? 0.5 : log ? Math.log(Math.max(floor, v) / floor) / Math.log(high / floor) : (v - low) / (high - low);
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
      const points = modelData.points.map(([x, y]): Point => [px(x), py(y)]);
      ctx.lineWidth = 0.6;
      modelData.cells.forEach(([a, b, c], i) => {
        const id = modelData.labels[i];
        ctx.fillStyle = field ? shade(normalize(field.values[i])) : id ? color(id - 1) : "#283b50";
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
        if (props.outlines) {
          ctx.strokeStyle = "rgba(255,255,255,.82)";
          ctx.lineWidth = 1.15;
          const edges = new Map<number, number>();
          modelData.cells.forEach((cell, i) =>
            cell.forEach((a, k) => {
              const b = cell[(k + 1) % 3],
                key = Math.min(a, b) * points.length + Math.max(a, b);
              if (edges.has(key) && edges.get(key) !== modelData.labels[i]) segment(...points[a], ...points[b]);
              edges.set(key, modelData.labels[i]);
            }),
          );
        }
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
      const css = getComputedStyle(canvas);
      const ink = (token: string) => css.getPropertyValue("--" + token).trim();
      const results = view === "result";
      if (props.paired || (zoom === 1 && tool !== "pan")) {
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
      ctx.fillStyle = css.backgroundColor;
      ctx.fillRect(0, 0, width, height);
      ctx.font = "11px ui-monospace, Menlo, monospace";
      ctx.fillStyle = ink("mute");
      ctx.save();
      ctx.beginPath();
      ctx.rect(left, top, w, h);
      ctx.clip();
      ctx.beginPath();
      ctx.rect(0, 0, width, height - (results ? 42 : 0));
      ctx.clip();
      ctx.strokeStyle = ink("grid");
      ctx.lineWidth = 0.6;
      if (props.grid) {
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
      }
      if (view === "design") {
        paintLayers();
        if (props.labels) {
          ctx.font = "500 12px -apple-system,Arial,sans-serif";
          ctx.textAlign = "center";
          const used: number[][] = [];
          for (const [i, s] of p.items.entries()) {
            if (s.hidden || i === selected || s.op !== "layer") continue;
            const size = ctx.measureText(s.name).width + 16,
              x = px(s.x),
              y = py(s.y + s.h / 2) - 21;
            if (
              y - 12 < top ||
              x - size / 2 < left ||
              x + size / 2 > left + w ||
              used.some(([a, b, c]) => Math.abs(a - x) < (size + c) / 2 + 4 && Math.abs(b - y) < 25)
            )
              continue;
            used.push([x, y, size]);
            ctx.fillStyle = ink("panel");
            ctx.beginPath();
            ctx.roundRect(x - size / 2, y - 11, size, 22, 4);
            ctx.fill();
            ctx.fillStyle = ink("mute");
            ctx.fillText(s.name, x, y + 4);
          }
          ctx.font = "11px ui-monospace,Menlo,monospace";
        }
      } else paintMesh();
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
      if (view === "design") {
        if (hover >= 0 && p.items[hover] && !drag && !boxStart) {
          ctx.strokeStyle = ink("ink");
          ctx.lineWidth = 1.5;
          ctx.stroke(path(p.items[hover]));
        }
        ctx.lineWidth = 1;
        ctx.strokeStyle = ink("blue");
        for (const i of props.ids) if (p.items[i] && !p.items[i].hidden) ctx.stroke(path(p.items[i]));
        ctx.setLineDash([4, 4]);
        for (const [x, y] of [...(p.guides ?? []), ...(align ? [align] : [])]) {
          if (Number.isFinite(x)) segment(px(x), top, px(x), top + h);
          if (Number.isFinite(y)) segment(left, py(y), left + w, py(y));
        }
        ctx.setLineDash([]);
        if (boxStart && end) {
          const [x, y] = boxStart,
            [a, b] = end;
          if (props.measure) {
            segment(px(x), py(y), px(a), py(b));
            ctx.fillStyle = ink("blue");
            ctx.fillText(numeric(Math.hypot(a - x, b - y)) + " µm", px(a), py(b) - 10);
          } else {
            ctx.fillStyle = "#63b5ff24";
            ctx.fillRect(px(x), py(y), px(a) - px(x), py(b) - py(y));
            ctx.strokeRect(px(x), py(y), px(a) - px(x), py(b) - py(y));
          }
        }
        if (selected === "boundary" && props.face >= 0) {
          ctx.lineWidth = 4;
          ctx.strokeStyle = "#f2ae50";
          const f = props.face;
          if (f < 2) segment(left + f * w, top, left + f * w, top + h);
          else segment(left, top + (3 - f) * h, left + w, top + (3 - f) * h);
        }
      }
      if (view === "design" && shape() && !shape()?.hidden && !shape()?.locked) {
        const s = shape()!;
        ctx.strokeStyle = ink("blue");
        ctx.lineWidth = 1.5;
        ctx.stroke(path(s));
        ctx.setLineDash([4, 3]);
        ctx.lineWidth = 1;
        ctx.strokeRect(px(s.x - s.w / 2), py(s.y + s.h / 2), s.w * scale, s.h * scale);
        ctx.setLineDash([]);
        if (s.kind !== "circle") {
          const x = px(s.x),
            y = py(s.y + s.h / 2) - 42;
          ctx.beginPath();
          ctx.arc(x, y, 5, 0, Math.PI * 2);
          ctx.strokeStyle = ink("blue");
          ctx.stroke();
        }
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
          lo = floor,
          hi = high;
        const grad = ctx.createLinearGradient(46, 0, width - 46, 0);
        colors.forEach((v, i) => grad.addColorStop(i / (colors.length - 1), v));
        ctx.fillStyle = lo === hi ? shade(0.5) : grad;
        ctx.fillRect(46, height - 31, width - 92, 8);
        ctx.fillStyle = ink("mute");
        ctx.textAlign = "left";
        ctx.fillText((floor > low ? "≤" : "") + numeric(lo), 46, height - 6);
        ctx.textAlign = "right";
        ctx.fillText(numeric(hi), width - 46, height - 6);
        ctx.textAlign = "center";
        ctx.fillText((log ? "log · " : "") + field.unit, width / 2, height - 6);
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
          if (p.physics.optical) labels.push((i === 0 ? p.bc.left : i === 2 ? p.bc.bottom : null) === "magnetic" ? "PMC" : "PEC");
          if (!labels.length) return;
          ctx.strokeStyle = ctx.fillStyle = i === props.face ? "#e29435" : ink("blue");
          ctx.lineWidth = 3;
          segment(a, b, c, d);
          ctx.textAlign = i === 0 ? "left" : i === 1 ? "right" : "center";
          ctx.fillText(labels.join(" / "), (a + c) / 2 + (i === 0 ? 8 : i === 1 ? -8 : 0), (b + d) / 2 + (i === 2 ? -8 : 16));
        });
      }
      if (view === "design" && ((shape() && !shape()?.hidden) || drag?.draft)) {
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
          const text = numeric(obj.h) + " µm";
          const tx = x + half + 10,
            ty = py(obj.y);
          ctx.fillStyle = ink("area");
          ctx.fillRect(tx - 3, ty - 8, ctx.measureText(text).width + 6, 16);
          ctx.fillStyle = ink("blue");
          ctx.fillText(text, tx, ty + 4);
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
    canvas.oncontextmenu = (e) => {
      e.preventDefault();
      const i = hit(e);
      if (view === "design" && i >= 0 && !props.ids.includes(i)) props.pick([i], false);
      props.menu(e.clientX, e.clientY);
    };
    canvas.ondblclick = (e) => {
      if (view !== "design" || !shape() || shape()!.locked) return;
      const r = canvas.getBoundingClientRect(),
        s = shape()!;
      props.editDimension(e.clientY - r.top < py(s.y + s.h / 2) || s.kind === "circle" ? "w" : "h");
    };
    canvas.onpointerdown = (e) => {
      if (!props.paired && (tool === "pan" || (zoom > 1 && (e.button === 1 || (e.shiftKey && view !== "design"))))) {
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
      if (view === "mesh" && modelData) {
        props.inspect(cellAt(modelData, [x, y]));
        return;
      }
      if (view !== "design" || tool === "pan") return;
      if (tool === "select") {
        const d = [Math.abs(x + p.w / 2), Math.abs(x - p.w / 2), Math.abs(y + p.h / 2), Math.abs(y - p.h / 2)];
        if (
          !props.measure &&
          Math.min(...d) * scale < 7 &&
          Math.abs(x) <= p.w / 2 + 7 / scale &&
          Math.abs(y) <= p.h / 2 + 7 / scale
        ) {
          props.edge(d.indexOf(Math.min(...d)));
          return;
        }
        if (props.measure) {
          canvas.setPointerCapture(e.pointerId);
          boxStart = [x, y];
          return;
        }
      }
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
      if (shape() && !shape()!.locked && !shape()!.hidden) {
        const s = shape()!;
        if (s.kind !== "circle" && Math.hypot((s.x - x) * scale, (s.y + s.h / 2 - y) * scale + 42) < 10) {
          rotation = true;
          drag = { x, y, original: copy(s) };
          return;
        }
        const v = corners(shape()!),
          index = v.findIndex(([a, b]) => Math.hypot(a - x, b - y) * scale < 11);
        if (index !== -1) {
          drag = { x, y, corner: v[(index + 2) % 4], original: copy(shape()) };
          return;
        }
      }
      const index = hit(e);
      if (index < 0) {
        if (
          shape() &&
          (Math.abs((y - shape()!.y - shape()!.h / 2) * scale - 20) < 11 ||
            (Math.abs((x - shape()!.x - shape()!.w / 2) * scale - 32) < 28 && Math.abs(y - shape()!.y) * scale < 12))
        )
          return;
        boxStart = [x, y];
        return;
      }
      if (e.shiftKey) {
        props.pick(group(index), true);
        return;
      }
      selected = index;
      moving = props.ids.includes(index) ? props.ids : group(index);
      if (moving.some((i) => p.items[i].locked)) {
        props.pick(moving, false);
        return;
      }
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
      if (boxStart) {
        end = location;
        draw();
        return;
      }
      if (!drag && view === "design" && tool === "select") {
        const i = hit(e),
          s = p.items[i];
        canvas.style.cursor = props.measure ? "crosshair" : s ? (s.locked ? "not-allowed" : "move") : "default";
        canvas.title = s
          ? s.name + " · " + s.w + " × " + s.h + " µm · " + (s.mat.tensor ? "tensor" : "n " + numeric(s.mat.n))
          : "";
        if (i !== hover) {
          hover = i;
          draw();
          canvas.style.cursor = s ? (s.locked ? "not-allowed" : "move") : "default";
        }
      }
      coords.current!.textContent = location.map((v) => v.toFixed(3)).join(", ") + " µm";
      if (!drag && view === "result" && modelData && inDomain(location)) {
        const f = modelData.fields[fieldIndex],
          i = cellAt(modelData, location);
        if (i >= 0) coords.current!.textContent += " · " + numeric(f.values[i], 6) + " " + f.unit;
      }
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
        if (rotation) {
          const theta = Math.atan2(y - s.y, x - s.x) - Math.PI / 2,
            cs = Math.cos(theta),
            sn = Math.sin(theta);
          const pts: Point[] =
            s.kind === "polygon"
              ? s.points
              : s.kind === "ellipse"
                ? Array.from({ length: 16 }, (_, i) => [Math.cos((i * Math.PI) / 8) / 2, Math.sin((i * Math.PI) / 8) / 2])
                : [
                    [-0.5, -0.5],
                    [0.5, -0.5],
                    [0.5, 0.5],
                    [-0.5, 0.5],
                  ];
          const rotated = pts.map(([a, b]) => [a * s.w * cs - b * s.h * sn, a * s.w * sn + b * s.h * cs]);
          const w = 2 * Math.max(...rotated.map(([a]) => Math.abs(a))),
            h = 2 * Math.max(...rotated.map(([, b]) => Math.abs(b)));
          if (w + 2 * Math.abs(s.x) <= p.w && h + 2 * Math.abs(s.y) <= p.h)
            Object.assign(shape()!, { kind: "polygon", w, h, points: rotated.map(([a, b]) => [a / w, b / h]) });
        } else if (drag.corner) {
          const dimensions = box(...drag.corner, x, y, s.kind);
          if (Math.min(dimensions.w, dimensions.h) * scale >= 4) Object.assign(shape()!, dimensions);
        } else {
          const shift: Point = [x - drag.x, y - drag.y];
          align = [NaN, NaN];
          for (const [k, axis] of (["x", "y"] as const).entries()) {
            const len = k ? "h" : "w";
            const rest = p.items.filter((r, i) => !moving.includes(i) && !r.hidden);
            const targets = [
              0,
              ...rest.flatMap((r) => [r[axis], r[axis] - r[len] / 2, r[axis] + r[len] / 2]),
              ...(p.guides ?? []).map((g) => g[k]),
            ];
            if (snap && !e.altKey) {
              let limit = 5 / scale,
                delta = 0;
              for (const target of targets)
                for (const edge of [0, -s[len] / 2, s[len] / 2]) {
                  const diff = target - (s[axis] + shift[k] + edge);
                  if (Math.abs(diff) < limit) {
                    delta = diff;
                    limit = Math.abs(diff);
                    align[k] = target;
                  }
                }
              shift[k] += delta;
            }
            for (const i of moving) {
              const a = props.project.items[i];
              shift[k] = clamp(shift[k], (a[len] - p[len]) / 2 - a[axis], (p[len] - a[len]) / 2 - a[axis]);
            }
            for (const i of moving) p.items[i][axis] = props.project.items[i][axis] + shift[k];
          }
        }
      }
      draw();
    };
    canvas.onpointerup = (e) => {
      if (boxStart) {
        const [x, y] = boxStart,
          [a, b] = end ?? boxStart;
        boxStart = end = null;
        if (props.measure) {
          props.distance(numeric(Math.hypot(a - x, b - y), 7) + " µm");
          draw();
          return;
        }
        props.pick(
          p.items.flatMap((s, i) =>
            !s.hidden &&
            s.x - s.w / 2 >= Math.min(x, a) &&
            s.x + s.w / 2 <= Math.max(x, a) &&
            s.y - s.h / 2 >= Math.min(y, b) &&
            s.y + s.h / 2 <= Math.max(y, b)
              ? [i]
              : [],
          ),
          e.shiftKey,
        );
        draw();
        return;
      }
      rotation = false;
      align = null;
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
        } else props.pick(moving.length ? moving : [selected], false);
      }
    };
    canvas.onpointercancel = () => {
      p.items = copy(props.project.items);
      rotation = false;
      align = null;
      boxStart = end = null;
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
    const wheel = (e: WheelEvent) => {
      if (drag || e.ctrlKey || (innerWidth <= 900 && !e.shiftKey)) return;
      e.preventDefault();
      props.zoomTo(clamp(zoom * Math.exp(-e.deltaY * 0.0015), 0.5, 6));
    };
    canvas.addEventListener("wheel", wheel, { passive: false });
    canvas.onpointerleave = () => {
      if (coords.current) coords.current.textContent = "";
    };
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    window.addEventListener("keydown", key);
    draw();
    return () => {
      observer.disconnect();
      canvas.removeEventListener("wheel", wheel);
      canvas.onpointerleave = null;
      canvas.oncontextmenu = null;
      canvas.ondblclick = null;
      window.removeEventListener("keydown", key);
      canvas.onpointerdown = canvas.onpointermove = canvas.onpointerup = canvas.onpointercancel = null;
    };
  }, [props]);
  return (
    <>
      <canvas
        ref={node}
        aria-label="Cross section in micrometers"
        id={props.active && !props.reference ? "canvas" : undefined}
        tabIndex={0}
      />
      <span ref={coords} className="coords" />
    </>
  );
}
