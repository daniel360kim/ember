import { Color, SRGBColorSpace } from "three";
import { colormap, type ColorScale } from "../../../lib/color";
import { theme } from "../../../lib/theme";
import type { UnitMeta } from "../../../lib/units";
import { readChannel, type Crowd, type Phase, type RocketState } from "./crowd";

/** What the colour of a rocket says. "state" is what has become of it; the others are recorded or follow from what is. */
export type Quantity = "state" | "tilt" | "nozzle" | "drift" | (string & {});

/** Writes the colour of rocket `n`, and how much of it covers the paint of the rocket, 0 to 1. */
export type Paint = (n: number, state: RocketState, time: number, into: Float32Array, at: number) => void;

export const PHASES: Record<Exclude<Phase, "waiting">, { label: string; color: string }> = {
  flying: { label: "Flying", color: theme.text }, lost: { label: "Lost", color: theme.danger }, held: { label: "Held to burnout", color: theme.ok }, timeout: { label: "Out of time", color: theme.warn },
};

const linear = (hex: string) => new Color(hex).toArray() as [number, number, number];

export function paintByState(): Paint {
  const colors = Object.fromEntries(Object.entries(PHASES).map(([phase, { color }]) => [phase, linear(color)])) as Record<string, [number, number, number]>;
  return (_, { phase }, __, into, at) => {
    const color = colors[phase] ?? [0, 0, 0];
    into[at] = color[0];
    into[at + 1] = color[1];
    into[at + 2] = color[2];
    into[at + 3] = phase === "flying" || phase === "waiting" ? 0 : 0.85;
  };
}

const STEPS = 256;

/** Colours by a value. A rocket that no longer flies has none and turns grey. */
export function paintByValue({ map, min, max }: ColorScale, valueOf: QuantityInfo["valueOf"]): Paint {
  const table = new Float32Array(3 * STEPS);
  const color = new Color();
  for (let i = 0; i < STEPS; i++) color.setRGB(...colormap(map).at(i / (STEPS - 1)), SRGBColorSpace).toArray(table, 3 * i);
  const none = linear(theme.textDisabled);
  return (n, state, time, into, at) => {
    const value = state.phase === "flying" ? valueOf(n, state, time) : NaN;
    const known = value === value;
    const i = known ? 3 * Math.round(Math.min(1, Math.max(0, (value - min) / (max - min))) * (STEPS - 1)) : 0;
    for (let k = 0; k < 3; k++) into[at + k] = known ? table[i + k]! : none[k]!;
    into[at + 3] = 0.95;
  };
}

// --- quantities ------------------------------------------------------------------------------------------

export interface QuantityInfo {
  label: string;
  unit: UnitMeta;
  scale: ColorScale;
  /** Of rocket `n`, whose state is known. */
  valueOf: (n: number, state: RocketState, time: number) => number;
}

const DEGREES: UnitMeta = { unit: "rad", display_unit: "deg", display_scale: 180 / Math.PI };
const RAD = Math.PI / 180;

/** Channels that say nothing as a colour, because the clock shows the same for all. */
const COLOURLESS = new Set(["flight_time"]);

/**
 * What the rockets of a snapshot can be coloured by. The scales of the usual quantities are the same for
 * every snapshot, so that a colour means the same in the first iteration and in the last one.
 */
export function quantitiesOf(crowd: Crowd): Record<string, QuantityInfo> {
  const { channels, meta } = crowd.snapshot;
  const limit = Number(meta.gimbal_limit) || 5 * RAD;
  const scale = (max: number, min = 0): ColorScale => ({ map: "sequential", min, max });
  const found: Record<string, QuantityInfo> = {};
  for (const [name, values] of Object.entries(channels)) {
    if (COLOURLESS.has(name)) continue;
    const valueOf = (n: number, _: RocketState, time: number) => readChannel(crowd, values, n, time);
    if (name === "tilt") found.tilt = { label: "Tilt", unit: DEGREES, scale: scale(20 * RAD), valueOf };
    else if (name === "reward") found.reward = { label: "Reward per second", unit: {}, scale: scale(1), valueOf };
    else found[name] = { label: name.charAt(0).toUpperCase() + name.slice(1).replaceAll("_", " "), unit: {}, scale: scale(...middleOf(values)), valueOf };
  }
  found.nozzle = { label: "Nozzle angle", unit: DEGREES, scale: { ...scale(limit), map: "thermal" }, valueOf: (_, { gimbal }) => Math.hypot(...gimbal) };
  found.drift = { label: "Distance from the pad", unit: { unit: "m" }, scale: scale(10), valueOf: (_, { position }) => Math.hypot(position[0], position[1]) };
  return found;
}

/** Range in which nearly all values lie, as [largest, smallest]. */
function middleOf(values: ArrayLike<number>): [number, number] {
  const some = Array.from({ length: Math.min(values.length, 4000) }, (_, i) => values[Math.floor((i * values.length) / Math.min(values.length, 4000))]!).filter(Number.isFinite).sort((a, b) => a - b);
  if (some.length === 0) return [1, 0];
  const [low, high] = [some[Math.floor(0.02 * (some.length - 1))]!, some[Math.ceil(0.98 * (some.length - 1))]!];
  return [high > low ? high : low + 1, low];
}
