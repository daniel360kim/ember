import type { AeroRunSpec } from "../../api/specs";
import type { FieldError, Tool } from "../../api/types";
import { equal } from "../../lib/equal";
import { humanize } from "../../lib/format";

/** What a person needs to know to choose a flow solver and to judge its numbers. */

export type SolverId = AeroRunSpec["solver"];

/** Settings of a run without its vehicle, which is the one on screen. */
export type RunSetup = Omit<AeroRunSpec, "vehicle">;

export interface SolverInfo {
  id: SolverId;
  name: string;
  /** What it is good for. */
  purpose: string;
  /** How long it takes. */
  time: string;
  /** Programs it cannot work without. */
  needs: readonly Tool[];
  /** Fields of AeroRunSpec that matter to it, the conditions first. */
  fields: readonly (keyof RunSetup)[];
  /** Conditions it can solve. */
  mach: readonly [number, number];
  alphaDeg: readonly [number, number];
}

const CONDITIONS = ["machs", "alphas_deg", "phis_deg"] as const;
const CFD: Omit<SolverInfo, "id" | "name"> = {
  purpose: "Separated flow behind the base and at large angles, and shock waves from transonic speeds up, around any closed shape. Nothing to mesh.",
  time: "Minutes to hours",
  needs: [],
  fields: [...CONDITIONS, "altitude", "power_on", "cells_per_diameter", "max_steps", "device", "save_database"],
  mach: [0, 10],
  alphaDeg: [0, 180],
};
const SU2: Pick<SolverInfo, "mach"> = { mach: [0.01, 10] };

/** Those that can be chosen, the quickest first. */
export const SOLVERS: readonly SolverInfo[] = [
  {
    id: "panel", name: "Panel method",
    purpose: "Normal force and centre of pressure of the actual shape at small angles, below Mach 0.9. Says nothing about drag.",
    time: "Seconds", needs: [], fields: [...CONDITIONS, "panels", "save_database"],
    mach: [0, 0.9], alphaDeg: [0, 30],
  },
  { id: "auto", name: "Built-in CFD", ...CFD },
  {
    id: "su2_axisymmetric", name: "SU2, body alone",
    purpose: "Friction, pressure and base drag of the body without fins, flying straight, from an external solver that is validated for it.",
    time: "Minutes per Mach number",
    needs: ["su2", "gmsh"], fields: ["machs", "altitude", "turbulence", "max_steps", "ranks", "save_database"], ...SU2, alphaDeg: [0, 0],
  },
  {
    id: "su2_3d", name: "SU2, whole vehicle",
    purpose: "Turbulent flow around body and fins at an angle of attack. The most complete of the four.",
    time: "Hours per condition",
    needs: ["su2", "gmsh"], fields: [...CONDITIONS, "altitude", "turbulence", "max_steps", "ranks", "save_database"], ...SU2, alphaDeg: [0, 90],
  },
];

/** Methods of the built-in solver. */
export const CFD_METHODS: readonly { value: SolverId; label: string }[] = [
  { value: "auto", label: "By Mach number" },
  { value: "lbm", label: "Lattice Boltzmann" },
  { value: "euler", label: "Euler" },
];

/** The entry of SOLVERS a run belongs to. */
export const solverInfo = (id: SolverId): SolverInfo => SOLVERS.find((s) => s.id === id) ?? SOLVERS.find((s) => s.id === "auto")!;

const SOURCES: Record<string, string> = {
  panel: "Panel method", auto: "Built-in CFD", lbm: "Lattice Boltzmann", euler: "Euler", tunnel: "Wind tunnel",
  su2_axisymmetric: "SU2, body alone", su2_3d: "SU2, whole vehicle", "su2-rans": "SU2 RANS", "su2-euler": "SU2 Euler",
};

/** Name of a solver, or of where a sample says it comes from. */
export const sourceName = (source: string): string => SOURCES[source] ?? humanize(source);

const INVISCID = "Flow without friction. Good for the normal force and for shock waves; the flight model does not use its axial force.";
const LIMITS: Record<string, string> = {
  panel: "Attached flow without friction: no drag, and none of the extra normal force that separated flow gives a long body beyond a few degrees.",
  lbm: "Friction and base pressure depend on the resolution; compare two of them before trusting the drag.",
  euler: INVISCID, "su2-euler": INVISCID,
  "su2-rans": "Turbulent from the nose on. Trust it where the residual fell and the forces settled.",
};

/** What to bear in mind about numbers from this source. */
export const limitsOf = (solver: SolverId | undefined, source: string): string =>
  [solver === "su2_axisymmetric" && "The body alone; fins and small parts are added from the built-in model.", LIMITS[source]].filter(Boolean).join(" ");

/** Tools of a solver that are not on this computer. */
export const missingTools = (solver: SolverInfo, tools: Record<Tool, boolean> | undefined): Tool[] => (tools ? solver.needs.filter((t) => !tools[t]) : []);

/** How to get them. */
export const INSTALLATION: Partial<Record<Tool, string>> = {
  su2: "SU2 is not installed. Get it with \"conda create -n su2 -c conda-forge su2\", then reload this page.",
  gmsh: "The mesher Gmsh is not installed. Get it with \"pip install 'ember-sim[cfd]'\", then reload this page.",
};

/** Conditions worth solving first, for a vehicle that gets to this Mach number. */
export function firstConditions({ id, alphaDeg }: SolverInfo, topMach: number): Pick<RunSetup, "machs" | "alphas_deg"> {
  const machs = id === "panel" && topMach > 0.45 ? [0.3, 0.6, 0.8] : [topMach];
  return { machs, alphas_deg: alphaDeg[1] === 0 ? [0] : id === "panel" ? [0, 2, 4] : [0, 4] };
}

/** Why a solver would refuse these conditions, by field. */
export function conditionProblems({ name, mach, alphaDeg }: SolverInfo, { machs, alphas_deg }: Pick<RunSetup, "machs" | "alphas_deg">): FieldError[] {
  const errors: FieldError[] = [];
  const outside = (values: readonly number[], [low, high]: readonly [number, number]) => values.some((v) => v < low || v > high);
  if (outside(machs, mach)) errors.push({ path: "machs", message: `${name} covers Mach ${mach[0]} to ${mach[1]}` });
  if (outside(alphas_deg, [0, 180])) errors.push({ path: "alphas_deg", message: "Angles go from 0 to 180°. For the other side turn the roll angle by 180°." });
  else if (outside(alphas_deg, alphaDeg)) errors.push({ path: "alphas_deg", message: `${name} covers angles up to ${alphaDeg[1]}°` });
  return errors;
}

/** Flows to solve. At zero incidence the roll angle makes no difference, but each is still solved. */
export const conditionCount = ({ machs, alphas_deg, phis_deg }: Pick<RunSetup, "machs" | "alphas_deg" | "phis_deg">): number => machs.length * alphas_deg.length * phis_deg.length;

const span = (values: readonly number[], to: string): string => {
  const [low, high] = [Math.min(...values), Math.max(...values)];
  return low === high ? String(low) : `${low}${to}${high}`;
};

/** "Mach 0.1 to 0.3, 0 to 8°", or "M 0.1–0.3, 0–8°" where there is little room. */
export function conditionsText(machs: readonly number[] = [], alphasDeg: readonly number[] = [], short = false): string {
  const to = short ? "–" : " to ";
  return [machs.length > 0 && `${short ? "M" : "Mach"} ${span(machs, to)}`, alphasDeg.length > 0 && `${span(alphasDeg, to)}°`].filter(Boolean).join(", ");
}

/** What a run is called unless somebody names it. Lists show its conditions next to the name. */
export const suggestedName = ({ solver }: Pick<RunSetup, "solver">, vehicle: string): string => `${vehicle}, ${sourceName(solver)}`;

/** The same settings for another solver. Conditions that were only suggested make way for the new suggestion. */
export function switchSolver(setup: RunSetup, to: SolverInfo, topMach: number): RunSetup {
  const suggested = firstConditions(solverInfo(setup.solver), topMach);
  const untouched = equal(suggested, { machs: setup.machs, alphas_deg: setup.alphas_deg });
  return { ...setup, solver: to.id, ...(untouched && firstConditions(to, topMach)) };
}

/** What is sent: angles that the solver has no field for are zero. */
export function runConfig(setup: RunSetup, vehicle: string): RunSetup {
  const { fields } = solverInfo(setup.solver);
  const without = (name: "alphas_deg" | "phis_deg") => (fields.includes(name) ? {} : { [name]: [0] });
  return { ...setup, ...without("alphas_deg"), ...without("phis_deg"), name: setup.name.trim() || suggestedName(setup, vehicle) };
}
