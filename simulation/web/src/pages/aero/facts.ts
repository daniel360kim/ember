import { figureOf } from "../../domain/figures";
import { formatDuration, formatNumber, humanize } from "../../lib/format";
import type { Flow } from "./flow";

/** What solvers say about their work in `FlowSolution.info`, in words. */

interface Fact {
  label: string;
  text: string;
}

/** Shown elsewhere, or of no interest to a person. */
const HIDDEN = ["warnings", "converged", "stopped", "key"];

/** Names and units that the key does not spell out, in the order to show them. */
const KNOWN: Record<string, { label: string; text?: (value: number) => string }> = {
  seconds: { label: "Time", text: (v) => formatDuration(v) },
  iterations: { label: "Iterations" },
  residual_drop: { label: "Residual fell by", text: (v) => `${formatNumber(v, 2)} orders` },
  force_change: { label: "Forces still moved by" },
  cells: { label: "Cells" },
  points: { label: "Points" },
  panels: { label: "Panels" },
  y_plus_mean: { label: "First cell, mean y+" },
  y_plus_max: { label: "First cell, largest y+" },
  turbulence: { label: "Turbulence model" },
  altitude: { label: "Altitude", text: (v) => `${formatNumber(v)} m` },
  su2: { label: "SU2 version" },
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
      text: KNOWN[key]?.text && typeof value === "number" ? KNOWN[key].text(value) : inWords(value as number | string | boolean),
    }));
  return reynolds ? [{ label: "Reynolds number", text: reynolds.toExponential(1).replace("e+", "e") }, ...facts] : facts;
}
