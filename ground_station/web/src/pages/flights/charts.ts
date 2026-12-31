import { SERIES, theme } from "@studio/lib/theme";
import type { Limit } from "@studio/charts/look";
import type { ChartLine } from "@/domain/LiveChart";
import { unitOf, type QuantityName } from "@/domain/format";
import type { NozzleUse } from "./figures";

export interface ChartPlan {
  id: string;
  title: string;
  lines: ChartLine[];
  /** The least that the y axis shows, so that noise does not fill the picture. */
  least?: Partial<Record<QuantityName, readonly [number, number]>>;
}

const axes = (prefix: string, of: QuantityName, names: readonly string[]): ChartLine[] => names.map((name) => ({ column: `${prefix}_${name}`, label: name, of }));

const PLANS: ChartPlan[] = [
  { id: "altitude", title: "Altitude", lines: [{ column: "altitude", label: "Altitude", of: "altitude" }], least: { altitude: [0, 2] } },
  { id: "climb", title: "Climb", lines: [{ column: "climb", label: "Climb", of: "climb" }], least: { climb: [-1, 1] } },
  {
    id: "attitude", title: "Lean", least: { angle: [-2, 2] },
    lines: [{ column: "tilt", label: "tilt", of: "angle", color: theme.text }, ...axes("lean", "angle", ["x", "y"]).map((line, i) => ({ ...line, color: SERIES[i] }))],
  },
  { id: "nozzle", title: "Nozzle", lines: axes("gimbal", "nozzle", ["x", "y"]), least: { nozzle: [-1, 1] } },
  { id: "gyro", title: "Turn rate", lines: axes("gyro", "rate", ["x", "y", "z"]), least: { rate: [-5, 5] } },
  { id: "accel", title: "Acceleration", lines: axes("accel", "accel", ["x", "y", "z"]), least: { accel: [-0.2, 1.2] } },
  { id: "battery", title: "Battery", lines: [{ column: "battery", label: "Battery", of: "volts" }] },
  { id: "pressure", title: "Air pressure", lines: [{ column: "pressure", label: "Air pressure", of: "pressure" }] },
];

/** What the second flight is worth being compared in. A color stands for a flight then, so every line gets a chart of its own. */
const COMPARED = new Set(["altitude", "climb", "tilt", "lean_x", "lean_y", "gimbal_x", "gimbal_y", "gyro_x", "gyro_y", "gyro_z", "accel_z"]);

/** The charts of a flight, or of one that is compared with another. Battery and pressure are only in some files. */
export function plansFor(recorded: (column: string) => boolean, comparing: { name: string; color: string } | null): ChartPlan[] {
  const present = PLANS.map((plan) => ({ ...plan, lines: plan.lines.filter((line) => recorded(line.column)) })).filter((plan) => plan.lines.length > 0);
  if (!comparing) return present;
  return present.flatMap((plan) =>
    plan.lines
      .filter((line) => COMPARED.has(line.column))
      .map((line) => ({
        ...plan, id: line.column, lines: [{ ...line, label: comparing.name, color: comparing.color }],
        title: line.column === "tilt" ? "Tilt" : plan.lines.length > 1 ? `${plan.title} ${line.label}` : plan.title,
      })),
  );
}

/** Lines at the limit of the nozzle, where it was reached. */
export function limitsFor(plan: ChartPlan, nozzle: NozzleUse | null): Limit[] {
  if (plan.lines[0]?.of !== "nozzle" || !nozzle || nozzle.limit === null) return [];
  return [{ y: nozzle.limit, label: "limit", unit: unitOf("nozzle") }, { y: -nozzle.limit, label: "", unit: unitOf("nozzle") }];
}
