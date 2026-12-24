import { figureOf } from "../../domain/figures";
import { formatDuration, formatNumber, humanize } from "../../lib/format";
import type { Flow } from "./flow";

/** What solvers say about their work in `FlowSolution.info`, in words. */

interface Fact {
  label: string;
  text: string;
}

/** Shown elsewhere, or of no interest to a person. */
const HIDDEN = ["converged", "stopped", "key"];

/** Names and units that the key does not spell out, in the order to show them. */
const KNOWN: Record<string, { label: string; text?: (value: number | string | boolean) => string }> = {
  seconds: { label: "Time", text: (v) => formatDuration(Number(v)) },
  iterations: { label: "Iterations" },
  steps: { label: "Steps" },
  residual_drop: { label: "Residual fell by", text: (v) => `${formatNumber(Number(v), 2)} orders` },
  force_change: { label: "Forces still moved by" },
  ca_spread: { label: "Scatter of the axial force" },
  cn_spread: { label: "Scatter of the normal force" },
  cells: { label: "Cells" },
  cells_per_diameter: { label: "Cells across the body" },
  points: { label: "Points" },
  panels: { label: "Panels" },
  skin_panels: { label: "Panels on the skin" },
  fin_panels: { label: "Panels on the fins" },
  cn_body: { label: "Normal force of the body" },
  cn_fins: { label: "Normal force of the fins" },
  supersonic_share: { label: "Skin beyond Mach 1", text: (v) => `${formatNumber(100 * Number(v), 2)} %` },
  friction_resolved: { label: "Boundary layer", text: (v) => (v ? "Resolved" : "Not resolved") },
  symmetric: { label: "Computed", text: (v) => (v ? "One half" : "Both halves") },
  y_plus_mean: { label: "First cell, mean y+" },
  y_plus_max: { label: "First cell, largest y+" },
  turbulence: { label: "Turbulence model" },
  altitude: { label: "Altitude", text: (v) => `${formatNumber(Number(v))} m` },
  su2: { label: "SU2 version" },
  device: { label: "Device", text: String },
};

const inWords = (value: number | string | boolean): string => {
  if (typeof value === "number") return Number.isInteger(value) ? value.toLocaleString("en-US") : formatNumber(value, 3);
  return typeof value === "string" ? humanize(value) : value ? "Yes" : "No";
};

export function solverFacts({ info, reynolds }: Pick<Flow, "info" | "reynolds">): Fact[] {
  const place = (key: string) => (key in KNOWN ? Object.keys(KNOWN).indexOf(key) : Infinity);
  const isPlain = (value: unknown): value is number | string | boolean => ["number", "string", "boolean"].includes(typeof value) && value !== "";
  const facts = Object.entries(info)
    .filter(([key, value]) => !HIDDEN.includes(key) && isPlain(value))
    .sort(([a], [b]) => place(a) - place(b) || 0)
    .map(([key, value]): Fact => ({
      label: KNOWN[key]?.label ?? figureOf(key).label,
      text: KNOWN[key]?.text?.(value as number | string | boolean) ?? inWords(value as number | string | boolean),
    }));
  return reynolds ? [{ label: "Reynolds number", text: reynolds.toExponential(1).replace("e+", "e") }, ...facts] : facts;
}
