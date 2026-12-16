import type { Project } from "./model";
import {
  Waves,
  Zap,
  Flame,
  Cable,
  Heater,
  Layers,
  Box,
  SwatchBook,
  Orbit,
  Triangle,
  SlidersHorizontal,
  ChartSpline,
} from "lucide-react";
export const modes = ["Geometry", "Materials", "Physics", "Mesh", "Study", "Results"] as const;
export type Mode = (typeof modes)[number];
const icons = [Box, SwatchBook, Orbit, Triangle, SlidersHorizontal, ChartSpline];
export function Modes({ mode, go, busy }: { mode: Mode; go: (m: Mode) => void; busy?: boolean }) {
  return (
    <div className="work-modes" role="group" aria-label="Workspace">
      {modes.map((name, i) => {
        const Icon = icons[i];
        return (
          <button
            key={name}
            data-view={name === "Geometry" ? "design" : name === "Results" ? "result" : name.toLowerCase()}
            disabled={busy}
            aria-pressed={mode === name}
            onClick={(e) => {
              go(name);
              e.currentTarget.scrollIntoView({ block: "nearest", inline: "nearest" });
            }}
          >
            <Icon />
            {name}
          </button>
        );
      })}
    </div>
  );
}

const physicsMarks = {
  scattering: [Waves, "Free-space scattering"],
  wave: [Waves, "Electromagnetics"],
  static: [Zap, "Electrostatics"],
  current: [Cable, "DC conduction"],
  heat: [Flame, "Heat transfer"],
  joule: [Heater, "Joule heating"],
  coupled: [Layers, "Multiphysics"],
  off: [Orbit, "No active physics"],
} as const;
export function physicsKind({ optical, heat, electric }: Project["physics"]): keyof typeof physicsMarks {
  if (optical) return heat || electric !== "off" ? "coupled" : "wave";
  if (heat) return electric === "current" ? "joule" : electric === "static" ? "coupled" : "heat";
  return electric;
}
export function PhysicsMark({ kind, label = false }: { kind: keyof typeof physicsMarks; label?: boolean }) {
  const [Icon, name] = physicsMarks[kind];
  return (
    <span className="physics-mark" title={name} aria-label={name}>
      <Icon aria-hidden="true" />
      {label && name}
    </span>
  );
}
