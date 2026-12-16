import { ReactNode, useState, useEffect, useRef } from "react";
import { Copy, Trash2, Pin, CornerDownLeft, Search, ArrowRight, ChevronDown, X } from "lucide-react";
import { Project, Selection, Result, Material, Point, Curve, faces, title, sample, numeric } from "./model";

export function NumberBox({
  label,
  value,
  onChange,
  unit = "",
  min = -1e18,
  max = 1e18,
  integer = false,
}: {
  label: string;
  value: number;
  onChange: (n: number) => void;
  unit?: string;
  min?: number;
  max?: number;
  integer?: boolean;
}) {
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (ref.current) ref.current.value = String(value);
  }, [value]);
  return (
    <label className="number">
      <span>{label}</span>
      <div>
        <input
          ref={ref}
          aria-label={label}
          type="number"
          step={integer ? 1 : "any"}
          min={min}
          max={max}
          defaultValue={value}
          onKeyDown={(e) => {
            if (e.key === "Escape") e.currentTarget.value = String(value);
            if (["Enter", "Escape"].includes(e.key)) e.currentTarget.blur();
          }}
          onBlur={(e) => {
            const el = e.currentTarget,
              n = el.valueAsNumber;
            if (!Number.isFinite(n) || !el.checkValidity()) {
              el.value = String(value);
              return;
            }
            if (value !== n) onChange(n);
          }}
        />
        {unit && <small>{unit}</small>}
      </div>
    </label>
  );
}
export function Choice({
  label,
  value,
  choices,
  onChange,
}: {
  label: string;
  value: string;
  choices: Record<string, string>;
  onChange: (v: string) => void;
}) {
  return (
    <label>
      <span>{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        {Object.entries(choices).map(([v, n]) => (
          <option key={v} value={v}>
            {n}
          </option>
        ))}
      </select>
    </label>
  );
}
export function Check({ label, value, onChange }: { label: string; value: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="check">
      <input type="checkbox" checked={value} onChange={(e) => onChange(e.target.checked)} />
      {label}
    </label>
  );
}
export function Group({ name, children }: { name: string; children: ReactNode }) {
  return (
    <section className="group">
      <h3>{name}</h3>
      {children}
    </section>
  );
}
export function Modal({ close, heading, children }: { close: () => void; heading: string; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    ref.current?.showModal();
  }, []);
  return (
    <dialog
      ref={ref}
      onCancel={close}
      onClick={(e) => {
        if (e.target === ref.current) close();
      }}
    >
      <div className="modal">
        <header>
          <h2>{heading}</h2>
          <button aria-label="Close dialog" onClick={close}>
            <X />
          </button>
        </header>
        {children}
      </div>
    </dialog>
  );
}
const media: Record<string, number> = {
  Air: 1,
  "Fused silica": 1.444,
  Silicon: 3.48,
  "Silicon nitride": 2,
  Water: 1.318,
  "Lithium niobate (extraordinary)": 2.14,
  Polymer: 1.5,
};
function Medium({ mat, project, change }: { mat: Material; project: Project; change: (k: keyof Material, v: number) => void }) {
  const [library, setLibrary] = useState(false),
    [search, setSearch] = useState("");
  const { electric, heat, optical } = project.physics;
  function value(k: keyof Material, label: string, unit: string, min?: number) {
    return <NumberBox label={label} unit={unit} value={mat[k]} onChange={(v) => change(k, v)} min={min} />;
  }
  return (
    <Group name="Material">
      {optical && (
        <>
          <button className="library" onClick={() => setLibrary(true)}>
            <Search />
            Find optical index
            <ChevronDown />
          </button>
          {value("n", "Refractive index", "", 0.0001)}
        </>
      )}
      {electric === "static" && value("eps", "Permittivity", "εᵣ", 1e-12)}
      {electric === "current" && value("sigma", "Conductivity", "S/m", 1e-18)}
      {heat && (
        <>
          {value("k", "Thermal k", "W/m/K", 1e-12)}
          {value("q", "Heat source", "W/m³")}
          {optical && value("dn", "dn/dT", "1/K")}
        </>
      )}
      {optical && electric !== "off" && value("r", "Pockels r₁₁", "pm/V")}
      <p>Illustrative constants. Set properties for your material and wavelength.</p>
      {library && (
        <Modal heading="Optical index" close={() => setLibrary(false)}>
          <input
            autoFocus
            aria-label="Search materials"
            placeholder="Search materials…"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
          <p>Approximate values at 1550 nm. Changes the scalar index only.</p>
          {Object.entries(media)
            .filter(([n]) => n.toLowerCase().includes(search.toLowerCase()))
            .map(([n, v]) => (
              <button
                className="example"
                key={n}
                onClick={() => {
                  change("n", v);
                  setLibrary(false);
                }}
              >
                {n}
                <b>n = {v}</b>
              </button>
            ))}
        </Modal>
      )}
    </Group>
  );
}
export function Plot({ curve, pinned }: { curve: Curve; pinned?: Curve | null }) {
  const both = [...curve.segments, ...(pinned?.segments || [])];
  let low = Infinity,
    high = -Infinity;
  for (const [, , v] of both) {
    low = Math.min(low, v);
    high = Math.max(high, v);
  }
  const path = (c: Curve) =>
    c.segments
      .map(([a, b, v], i) => {
        const y = high === low ? 56 : 105 - (98 * (v - low)) / (high - low);
        return (i ? "L" : "M") + (6 + (a / c.length + 0.5) * 238) + " " + y + " H" + (6 + (b / c.length + 0.5) * 238);
      })
      .join(" ");
  return (
    <div className="plot">
      <small>{numeric(high)}</small>
      <svg viewBox="0 0 250 112" fill="none" strokeWidth="1.7" aria-label="Line profile">
        <path stroke="var(--blue)" d={path(curve)} />
        {pinned && <path stroke="#e99646" strokeDasharray="4 3" d={path(pinned)} />}
      </svg>
      <small>{numeric(low)}</small>
      <div className="spread">
        <small>{-curve.length / 2}</small>
        <small>{curve.vertical ? "y" : "x"} (µm)</small>
        <small>{curve.length / 2}</small>
      </div>
    </div>
  );
}
type Edit = (fn: (p: Project) => void) => void;
type Props = {
  p: Project;
  node: Selection;
  edit: Edit;
  choose: (n: Selection) => void;
  remove: () => void;
  duplicate: () => void;
  mesh: () => void;
  result: Result | null;
  point: Point | null;
  field: number;
  vertical: boolean;
  direction: (v: boolean) => void;
  pin: Curve | null;
  setPin: (c: Curve | null) => void;
};
export function Properties({
  p,
  node,
  edit,
  choose,
  remove,
  duplicate,
  mesh,
  result,
  point,
  field,
  vertical,
  direction,
  pin,
  setPin,
}: Props) {
  const physics = p.physics,
    study = p.study;
  if (node === "domain")
    return (
      <>
        <Group name="Simulation domain">
          {(["w", "h"] as const).map((k) => (
            <NumberBox
              key={k}
              label={k === "w" ? "Width" : "Height"}
              unit="µm"
              min={0.001}
              max={1e5}
              value={p[k]}
              onChange={(v) => edit((d) => (d[k] = v))}
            />
          ))}
          <p>Centered at (0, 0). The background fills the entire domain.</p>
        </Group>
        <Medium project={p} mat={p.bg} change={(k, v) => edit((d) => (d.bg[k] = v))} />
      </>
    );
  if (typeof node === "number") {
    const s = p.items[node];
    if (!s) return null;
    const keys = s.kind === "circle" ? (["x", "y", "w"] as const) : (["x", "y", "w", "h"] as const);
    return (
      <>
        <Group name={title(s.kind)}>
          <input
            key={s.name}
            maxLength={40}
            aria-label="Object name"
            defaultValue={s.name}
            onKeyDown={(e) => {
              if (e.key === "Enter") e.currentTarget.blur();
            }}
            onBlur={(e) => {
              const value = e.target.value.trim();
              if (value && value !== s.name) edit((d) => (d.items[node].name = value));
            }}
          />
          {keys.map((k) => (
            <NumberBox
              key={k}
              label={{ x: "Center x", y: "Center y", w: s.kind === "circle" ? "Diameter" : "Width", h: "Height" }[k]}
              value={s[k]}
              unit="µm"
              min={k === "w" || k === "h" ? 0.000001 : -1e5}
              max={1e5}
              onChange={(v) =>
                edit((d) => {
                  d.items[node][k] = v;
                  if (k === "w" && s.kind === "circle") d.items[node].h = v;
                })
              }
            />
          ))}
          {node > 0 && (
            <Choice
              label="Combine"
              value={s.op}
              choices={{ layer: "New layer", union: "Union", subtract: "Subtract", intersect: "Intersect" }}
              onChange={(v) => edit((d) => (d.items[node].op = v as typeof s.op))}
            />
          )}
          <div className="row">
            <button onClick={duplicate}>
              <Copy />
              Duplicate
            </button>
            <button onClick={remove}>
              <Trash2 />
              Delete
            </button>
          </div>
        </Group>
        {s.op === "layer" ? (
          <Medium project={p} mat={s.mat} change={(k, v) => edit((d) => (d.items[node].mat[k] = v))} />
        ) : (
          <Group name="Combined region">
            <p>This shape modifies the preceding layer and shares its material.</p>
          </Group>
        )}
      </>
    );
  }
  if (node === "physics")
    return (
      <>
        <Group name="Physics">
          <Check label="Optical modes" value={physics.optical} onChange={(v) => edit((d) => (d.physics.optical = v))} />
          <Check label="Heat transfer" value={physics.heat} onChange={(v) => edit((d) => (d.physics.heat = v))} />
          <Choice
            label="Electrical"
            value={physics.electric}
            choices={{ off: "Off", current: "DC current", static: "Electrostatics" }}
            onChange={(v) => edit((d) => (d.physics.electric = v as typeof physics.electric))}
          />
        </Group>
        <Group name="Coupling">
          {physics.heat && physics.electric === "current" && <p>Current → Joule heating</p>}
          {physics.heat && physics.optical && <p>Temperature → Optical index</p>}
          {physics.optical && physics.electric !== "off" && <p>Electric field → Pockels effect</p>}
          <p>Select a layer or the domain to edit its active material properties.</p>
          <button className="outline" onClick={() => choose("boundary")}>
            Set boundaries <ArrowRight />
          </button>
        </Group>
      </>
    );
  if (node === "boundary")
    return (
      <>
        {(["electric", "heat"] as const).map((key) => {
          const heat = key === "heat";
          if (heat ? !physics.heat : physics.electric === "off") return null;
          return (
            <Group key={key} name={heat ? "Heat transfer" : "Electrical"}>
              {p.bc[key].map((c, i) => (
                <div className="face" key={i}>
                  <Choice
                    label={faces[i]}
                    choices={{
                      free: "Insulated",
                      fixed: heat ? "Temperature" : "Potential",
                      flux: "Inward flux",
                      ...(heat ? { film: "Convection" } : {}),
                    }}
                    value={c.type}
                    onChange={(v) =>
                      edit((d) => {
                        const b = d.bc[key][i];
                        b.type = v as typeof c.type;
                        if (v === "film" && b.value <= 0) b.value = 10;
                        if (v === "fixed" && heat && !b.value) b.value = 293.15;
                      })
                    }
                  />
                  {c.type !== "free" && (
                    <NumberBox
                      label={c.type === "film" ? "Film h" : c.type === "fixed" ? "Value" : "Flux"}
                      value={c.value}
                      unit={
                        c.type === "film"
                          ? "W/m²/K"
                          : c.type === "fixed"
                            ? heat
                              ? "K"
                              : "V"
                            : heat
                              ? "W/m²"
                              : physics.electric === "static"
                                ? "C/m²"
                                : "A/m²"
                      }
                      onChange={(v) => edit((d) => (d.bc[key][i].value = v))}
                    />
                  )}
                  {c.type === "film" && (
                    <NumberBox
                      label="Ambient"
                      unit="K"
                      value={c.ambient}
                      min={0}
                      onChange={(v) => edit((d) => (d.bc[key][i].ambient = v))}
                    />
                  )}
                </div>
              ))}
            </Group>
          );
        })}
        {physics.optical && (
          <Group name="Optical walls">
            {(["left", "bottom"] as const).map((k) => (
              <Choice
                key={k}
                label={title(k)}
                choices={{ pec: "Electric", magnetic: "Magnetic" }}
                value={p.bc[k] ?? "pec"}
                onChange={(v) => edit((d) => (d.bc[k] = v === "pec" ? null : "magnetic"))}
              />
            ))}
            <p>Right and top are perfect electric conductors.</p>
          </Group>
        )}
      </>
    );
  if (node === "mesh")
    return (
      <Group name="Mesh">
        <NumberBox
          label="Resolution"
          integer
          min={4}
          max={64}
          value={study.res}
          onChange={(v) => edit((d) => (d.study.res = v))}
        />
        <p>Intervals along the longest side. Interfaces add nodes.</p>
        <button className="outline" onClick={mesh}>
          Generate mesh <CornerDownLeft />
        </button>
        {result && (
          <p>
            {result.points.length.toLocaleString()} nodes · {result.cells.length.toLocaleString()} triangles
          </p>
        )}
      </Group>
    );
  if (node === "study")
    return (
      <Group name="Study settings">
        {physics.optical ? (
          <>
            <NumberBox
              label="Wavelength"
              unit="nm"
              min={1}
              value={study.wavelength}
              onChange={(v) => edit((d) => (d.study.wavelength = v))}
            />
            <NumberBox
              label="Modes"
              min={1}
              max={6}
              integer
              value={study.count}
              onChange={(v) => edit((d) => (d.study.count = v))}
            />
            <NumberBox
              label="Target index"
              min={0}
              max={100}
              value={study.target}
              onChange={(v) => edit((d) => (d.study.target = v))}
            />
            <Choice
              label="Field order"
              choices={{ 1: "Linear", 2: "Quadratic" }}
              value={String(study.order)}
              onChange={(v) => edit((d) => (d.study.order = Number(v)))}
            />
            <p>Target 0 uses 97% of the largest active index.</p>
          </>
        ) : (
          <p>Steady-state calculation.</p>
        )}
      </Group>
    );
  if (!result?.fields.length) return null;
  const f = result.fields[field],
    curve = sample(result, p, field, vertical, point);
  const match = pin && pin.vertical === vertical && pin.field === curve.field && pin.length === curve.length ? pin : null;
  const idx = point
    ? result.cells.findIndex((cell) => {
        const [x, y] = point;
        const cross = (a: Point, b: Point) => (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
        const [a, b, c] = cell.map((i) => result.points[i]),
          v = [cross(a, b), cross(b, c), cross(c, a)];
        return Math.min(...v) >= -1e-14 || Math.max(...v) <= 1e-14;
      })
    : -1;
  return (
    <>
      <Group name="Solution">
        {result.metrics.map(([name, v]) => (
          <div className="metric" key={name}>
            {name}
            <b>{v}</b>
          </div>
        ))}
      </Group>
      <Group name="Line profile">
        <div className="spread">
          <button onClick={() => direction(!vertical)}>{vertical ? "Vertical" : "Horizontal"} ↔</button>
          <button onClick={() => setPin(pin ? null : curve)}>
            <Pin />
            {pin ? "Unpin" : "Pin profile"}
          </button>
        </div>
        <p>
          {curve.caption} · {f.unit}
        </p>
        <Plot curve={curve} pinned={match} />
        {pin && (
          <p>
            {match ? "Dashed" : "Hidden"} · {pin.field} · {pin.caption}
          </p>
        )}
      </Group>
      <Group name="Probe">
        {idx < 0 || !point ? (
          <p>Click a triangle to read its field.</p>
        ) : (
          <>
            <p>
              {p.items[result.labels[idx] - 1]?.name ?? "Background"} · ({point.map((v) => numeric(v)).join(", ")}) µm
            </p>
            <div className="metric">
              {f.name}
              <b>
                {numeric(f.values[idx], 7)} {f.unit}
              </b>
            </div>
          </>
        )}
      </Group>
    </>
  );
}
