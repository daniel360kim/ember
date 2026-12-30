import type { ChannelInfo } from "../../../api/types";
import { channelSeries, type Limit, type LineSeries } from "../../../charts";
import { SERIES } from "../../../lib/theme";
import type { Flight } from "../../../state/flights";

/** Which charts are drawn of a flight, or of several over each other. */

/** What says most about a flight that was steered, and about one that was not. */
export const FIRST_CHARTS = {
  steered: ["tilt", "gimbal", "gimbal_command", "mount_rotation", "omega", "speed", "altitude"],
  passive: ["altitude", "speed", "load_factor", "alpha", "stability", "tilt"],
};

/** Channels drawn dashed in the chart of another one: what was asked for or estimated next to what was. */
const NEXT_TO: Record<string, { host: string; word: string }> = {
  gimbal_command: { host: "gimbal", word: "command" }, nav_altitude: { host: "altitude", word: "estimated" }, nav_vertical_speed: { host: "vertical_speed", word: "estimated" },
};

export interface ChartPlan {
  id: string;
  title: string;
  /** The channel, and the one that goes with it if both are wanted. */
  channels: string[];
  /** The only component shown; null for all of them. */
  component: number | null;
}

/** Channels to choose from, by group and in the order of the server. */
export function channelGroups(channels: Record<string, ChannelInfo>, recorded: ReadonlySet<string>): [string, { name: string; label: string }[]][] {
  const groups = new Map<string, { name: string; label: string }[]>();
  for (const [name, { group, label }] of Object.entries(channels)) if (recorded.has(name)) groups.set(group, [...(groups.get(group) ?? []), { name, label }]);
  return [...groups];
}

/**
 * One chart per chosen channel that was recorded. When flights are compared a colour stands for a
 * flight, so every component of a vector gets a chart of its own.
 */
export function plansFor(chosen: readonly string[], channels: Record<string, ChannelInfo>, recorded: ReadonlySet<string>, comparing: boolean): ChartPlan[] {
  const wanted = chosen.filter((name) => recorded.has(name) && channels[name]);
  const guests = (host: string) => wanted.filter((name) => NEXT_TO[name]?.host === host);
  const plans: ChartPlan[] = [];
  for (const name of wanted) {
    const guest = NEXT_TO[name];
    if (guest && wanted.includes(guest.host)) continue;
    const { label, components } = channels[name]!;
    const drawn = comparing ? [name] : [name, ...guests(name)];
    if (comparing && components.length > 1) components.forEach((component, i) => plans.push({ id: `${name}.${i}`, title: `${label}, ${component}`, channels: drawn, component: i }));
    else plans.push({ id: name, title: label, channels: drawn, component: null });
  }
  return plans;
}

/** A flight as a line of its own in every chart. */
export interface Drawn {
  id: string;
  name: string;
  flight: Flight;
  color: string;
}

export function seriesFor(plan: ChartPlan, flights: readonly Drawn[], channels: Record<string, ChannelInfo>): LineSeries[] {
  const [name] = plan.channels as [string];
  if (flights.length === 1) {
    const { flight } = flights[0]!;
    return plan.channels.flatMap((channel) =>
      channelSeries(flight, channels, channel).map((line, i): LineSeries => {
        const word = NEXT_TO[channel]?.word;
        const guest = channel !== name && word;
        return { ...line, color: SERIES[i % SERIES.length], ...(guest && { dashed: true, label: channels[channel]!.components.length > 1 ? `${line.label} ${word}` : word }) };
      }),
    );
  }
  return flights.flatMap(({ id, name: label, flight, color }) => {
    const line = channelSeries(flight, channels, name)[plan.component ?? 0];
    return line ? [{ ...line, id, label, color, x: flight.time }] : [];
  });
}

/** The states a flight computer goes through until touchdown: values 1 to 5 of "computer_state" (ember_sim.deploy.firmware.STATES). */
const STATES = ["armed", "boost", "coast", "apogee", "descent"];

/** Lines worth knowing about: how far the nozzle can go, where a margin gets thin, and what the numbers of states mean. */
export function limitsFor(channel: string, { limit, largest, steered }: { limit: number | null; largest: number; steered: boolean }): Limit[] {
  if (channel === "computer_state") return STATES.map((label, i) => ({ y: i + 1, label }));
  // Far from the limit it would only press the curve flat.
  if ((channel === "gimbal" || channel === "gimbal_command") && limit !== null && largest > limit / 2) return [{ y: limit, label: "limit" }, { y: -limit, label: "limit" }];
  if (channel === "stability" && !steered) return [{ y: 1, label: "1 cal" }];
  return [];
}

// --- the path -------------------------------------------------------------------------------------

/** Channels that say nothing as a colour. */
const COLOURLESS = new Set(["position", "quaternion", "inertia"]);

export const colourable = (name: string): boolean => !COLOURLESS.has(name);

/** One value per sample: the channel, or the length of a vector. */
export function magnitudes(flight: Flight, name: string): Float32Array | null {
  const channel = flight.channel(name);
  if (!channel) return null;
  const { data, size } = channel;
  if (size === 1) return flight.component(name);
  return Float32Array.from({ length: data.length / size }, (_, i) => {
    let sum = 0;
    for (let k = 0; k < size; k++) sum += data[i * size + k]! ** 2;
    return Math.sqrt(sum);
  });
}

// --- the part of the flight on screen -----------------------------------------------------------------

export type Span = "burn" | "climb" | "all";

export interface SpanOption {
  value: Span;
  label: string;
  range: [number, number];
}

/** Parts of a flight that can be looked at on their own, as far as there are any. */
export function spansOf(flight: Flight, { burnout, apogee }: { burnout: number | null; apogee: number | null }): SpanOption[] {
  const end = flight.duration;
  const part = (value: Span, label: string, to: number | null, more: number): SpanOption[] => (to !== null && to + more < 0.9 * end ? [{ value, label, range: [0, to + more] }] : []);
  return [...part("burn", "Burn", burnout, 0.02), ...part("climb", "Climb", apogee, 0.5), { value: "all", label: "All", range: [0, end] }];
}
