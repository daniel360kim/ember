import type { FlightEvent } from "../api/types";
import { Flight } from "../state/flights";

interface Recorded {
  time: number[];
  /** Per channel one value per sample, or one list of components. */
  channels?: Record<string, (number | number[])[]>;
  /** [name, time, detail] */
  events?: [string, number, string?][];
  summary?: Record<string, number | null>;
}

/** A flight as the server would send it. Events take altitude and speed from the channels. */
export function flightOf({ time, channels = {}, events = [], summary = {} }: Recorded): Flight {
  const columns = Object.entries(channels).map(([name, rows]) => [name, Float32Array.from(rows.flat()), Array.isArray(rows[0]) ? [rows.length, rows[0].length] : [rows.length]] as const);
  const scalar = (name: string, at: number) => Number(channels[name]?.[Math.max(0, time.findLastIndex((t) => t <= at))] ?? 0);
  return new Flight({
    header: {
      events: events.map(([name, at, detail = ""]): FlightEvent => ({ name, time: at, detail, altitude: scalar("altitude", at), speed: scalar("speed", at) })),
      summary, parameters: {}, warnings: [], channels: Object.keys(channels),
      arrays: Object.fromEntries(columns.map(([name, , shape]) => [name, { dtype: "f4" as const, shape, offset: 0 }])),
    },
    arrays: { time: Float64Array.from(time), ...Object.fromEntries(columns.map(([name, data]) => [name, data])) },
  });
}
