import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { ChartLine } from "@/domain/LiveChart";
import type { QuantityName } from "@/domain/format";
import { SERIES, theme } from "@studio/lib/theme";

const [X, Y, Z] = SERIES;

export interface ChartKind {
  id: string;
  title: string;
  lines: ChartLine[];
  table?: "fast" | "slow";
  least: Partial<Record<QuantityName, readonly [number, number]>>;
  /** Share of the height, and the least of it in px: every unit has a pane of its own. */
  share: number;
  height: number;
}

const ONE = { share: 1, height: 104 };

/** Everything that the charts can show, in the order of the page. An axis has the same color in all of them. */
export const CHARTS: ChartKind[] = [
  {
    id: "altitude", title: "Altitude and climb", share: 1.7, height: 160, least: { altitude: [0, 5], climb: [-2, 2] },
    lines: [{ column: "altitude", label: "Altitude", of: "altitude", color: X }, { column: "climb", label: "Climb rate", of: "climb", color: SERIES[3] }],
  },
  {
    id: "attitude", title: "Attitude", ...ONE, least: { angle: [-5, 10] },
    lines: [
      { column: "tilt", label: "Tilt", of: "angle", color: theme.text },
      { column: "lean_x", label: "Lean x", of: "angle", color: X },
      { column: "lean_y", label: "Lean y", of: "angle", color: Y },
    ],
  },
  {
    id: "rates", title: "Turn rates", ...ONE, least: { rate: [-5, 5] },
    lines: [
      { column: "gyro_x", label: "About x", of: "rate", color: X },
      { column: "gyro_y", label: "About y", of: "rate", color: Y },
      { column: "gyro_z", label: "Spin", of: "rate", color: Z },
    ],
  },
  {
    id: "accel", title: "Acceleration", ...ONE, least: { accel: [-0.5, 1.5] },
    lines: [
      { column: "accel_x", label: "x", of: "accel", color: X },
      { column: "accel_y", label: "y", of: "accel", color: Y },
      { column: "accel_z", label: "Along the rocket", of: "accel", color: Z },
    ],
  },
  {
    id: "nozzle", title: "Nozzle command", ...ONE, least: { nozzle: [-1, 1] },
    lines: [{ column: "gimbal_x", label: "x", of: "nozzle", color: X }, { column: "gimbal_y", label: "y", of: "nozzle", color: Y }],
  },
  {
    id: "volts", title: "Voltages", ...ONE, table: "slow", least: { volts: [0, 7] },
    lines: [
      { column: "battery", label: "Battery", of: "volts", color: theme.text },
      { column: "v6", label: "6 V", of: "volts", color: X },
      { column: "v5", label: "5 V", of: "volts", color: Y },
      { column: "v3", label: "3.3 V", of: "volts", color: Z },
    ],
  },
];

interface Choice {
  charts: string[];
  /** Seconds in sight, null for everything. */
  window: number | null;
}

/** What the charts show, kept between visits. */
export const useChoice = create<Choice>()(persist((): Choice => ({ charts: ["altitude", "attitude"], window: 30 }), { name: "ember-gs.flight" }));

/** Puts one in or takes it out. The last one stays. */
export function toggleChart(id: string): void {
  useChoice.setState(({ charts }) => {
    const next = charts.includes(id) ? charts.filter((c) => c !== id) : [...charts, id];
    return { charts: next.length > 0 ? next : charts };
  });
}
