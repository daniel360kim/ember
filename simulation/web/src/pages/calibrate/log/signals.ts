import type { LogReading, LogSignal } from "../../../api/types";
import type { LineSeries } from "../../../charts";
import { SERIES } from "../../../lib/theme";

/** Which charts show the signals of a log. */

export interface SignalChart {
  id: string;
  title: string;
  series: LineSeries[];
}

interface Plan {
  id: string;
  title: string;
  /** Quantities with their names in the legend. */
  lines: [quantity: string, label: string][];
}

/** What tells most comes first. */
const PLANS: Plan[] = [
  { id: "height", title: "Altitude", lines: [["altitude", "barometer"], ["position.up", "satellite receiver"]] },
  { id: "force", title: "Specific force", lines: [["specific_force.z", "along the rocket"], ["load_factor", "magnitude"], ["acceleration.up", "upwards, without gravity"]] },
  { id: "speed", title: "Speed", lines: [["vertical_speed", "vertical"], ["speed", "total"]] },
  { id: "nozzle", title: "Nozzle command", lines: [["gimbal_command.x", "x"], ["gimbal_command.y", "y"]] },
  { id: "tilt", title: "Tilt from vertical", lines: [["tilt", "tilt"]] },
  { id: "rates", title: "Rates", lines: [["omega.x", "x"], ["omega.y", "y"], ["omega.z", "roll"]] },
  { id: "drift", title: "Position", lines: [["position.east", "east"], ["position.north", "north"]] },
  { id: "sideways", title: "Specific force across the rocket", lines: [["specific_force.x", "x"], ["specific_force.y", "y"]] },
];

/** Angle between the long axis and the vertical, from the attitude that a flight computer has recorded. */
function tiltOf(signals: LogReading["signals"]): LogSignal | null {
  const [x, y] = [signals["quaternion.x"], signals["quaternion.y"]];
  if (!x || !y || x.value.length !== y.value.length) return null;
  const value = x.value.map((v, i) => (v === null || y.value[i] === null ? null : Math.acos(Math.max(-1, Math.min(1, 1 - 2 * (v ** 2 + y.value[i]! ** 2))))));
  return { ...x, label: "Tilt from vertical", unit: "rad", display_unit: "deg", display_scale: 180 / Math.PI, value };
}

/** Charts of everything in a log that people can read, with times counted from the liftoff, or by the clock of the log if nobody knows when that was. */
export function signalCharts({ signals, liftoff }: Pick<LogReading, "signals" | "liftoff">): SignalChart[] {
  const tilt = signals.tilt ?? tiltOf(signals);
  const all: LogReading["signals"] = tilt ? { ...signals, tilt } : signals;
  const start = liftoff?.time ?? 0;
  return PLANS.flatMap(({ id, title, lines }): SignalChart[] => {
    const series = lines.flatMap(([quantity, label], i): LineSeries[] => {
      const signal = all[quantity];
      if (!signal) return [];
      const { unit, display_unit, display_scale } = signal;
      return [{ id: quantity, label, x: signal.time.map((t) => t - start), y: signal.value, color: SERIES[i], unit: display_unit ? { unit, display_unit, display_scale } : { unit } }];
    });
    return series.length > 0 ? [{ id, title, series }] : [];
  });
}

/** When the first signal begins and the last one ends, on the axis of the charts. */
export function extentOf({ signals, liftoff }: Pick<LogReading, "signals" | "liftoff">): [begin: number, end: number] {
  const times = Object.values(signals).flatMap(({ time }) => (time.length > 0 ? [time[0]!, time.at(-1)!] : []));
  return times.length > 0 ? [Math.min(...times) - (liftoff?.time ?? 0), Math.max(...times) - (liftoff?.time ?? 0)] : [0, 0];
}

export interface Peaks {
  /** Highest point above the pad, m. */
  height: number | null;
  /** Largest specific force or acceleration while the motor may have burned, m/s². */
  force: number | null;
}

/** The highest values until the apogee. What comes after that are parachutes and landings. */
export function peaksOf({ signals, apogee }: Pick<LogReading, "signals" | "apogee">): Peaks {
  const peak = (names: string[]): number | null => {
    const signal = names.map((name) => signals[name]).find(Boolean);
    if (!signal) return null;
    const known = signal.value.filter((v, i): v is number => v !== null && (apogee === null || signal.time[i]! <= apogee));
    return known.length > 0 ? Math.max(...known) : null;
  };
  return { height: peak(["altitude", "position.up"]), force: peak(["specific_force.z", "load_factor", "acceleration.up"]) };
}
