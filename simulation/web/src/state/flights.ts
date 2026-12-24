import { useEffect } from "react";
import { api } from "../api/client";
import type { Container, EmberArray } from "../api/emb1";
import type { FlightEvent, FlightHeader } from "../api/types";
import { column } from "../lib/sample";
import { fetchQuery, useInStep, useQuery, type Query } from "./query";

/** One simulated flight. Channel names and units are those of GET /api/channels. */
export class Flight {
  readonly time: EmberArray;
  readonly events: FlightEvent[];
  readonly summary: Record<string, number | null>;
  /** Episode parameters that differed from nominal. */
  readonly parameters: Record<string, unknown>;
  readonly warnings: string[];
  private readonly container: Container<FlightHeader>;
  private readonly columns = new Map<string, Float32Array>();

  constructor(container: Container<FlightHeader>) {
    const { header, arrays } = container;
    if (!arrays.time) throw new Error("the flight has no time axis");
    this.container = container;
    this.time = arrays.time;
    this.events = header.events;
    this.summary = header.summary;
    this.parameters = header.parameters;
    this.warnings = header.warnings;
  }

  /** What the rocket did. The other events are what its flight computer believed and ordered (COMPUTER_EVENTS in ember_sim.sim.result). */
  get happened(): FlightEvent[] {
    return this.events.filter(({ name }) => name !== "flight_computer" && name !== "release");
  }

  /** Height at a moment of the flight, m above ground. Null while the rocket stands or lies there, because that would be the height of its centre of gravity. */
  heightAt({ time, altitude }: Pick<FlightEvent, "time" | "altitude">): number | null {
    const at = (name: string) => this.events.find((e) => e.name === name)?.time ?? Infinity;
    return time > at("liftoff") && time < at("landing") ? altitude : null;
  }

  get channels(): string[] {
    return Object.keys(this.container.arrays).filter((name) => name !== "time");
  }

  get duration(): number {
    return this.time.length ? this.time[this.time.length - 1]! : 0;
  }

  /** Row-major samples and the number of components per sample. */
  channel(name: string): { data: EmberArray; size: number } | null {
    const data = this.container.arrays[name];
    return data ? { data, size: this.container.header.arrays[name]!.shape[1] ?? 1 } : null;
  }

  /** One component as a contiguous column. */
  component(name: string, index = 0): Float32Array | null {
    const key = `${name}.${index}`;
    const known = this.columns.get(key);
    if (known) return known;
    const channel = this.channel(name);
    if (!channel || index >= channel.size) return null;
    const values = column(channel.data, channel.size, index);
    this.columns.set(key, values);
    return values;
  }
}

/** Trajectories of N rockets on a common clock, recorded while training. Arrays are [time][rocket][...]. */
export class Snapshot {
  readonly time: EmberArray;
  /** Number of rockets. */
  readonly count: number;
  readonly position: EmberArray;
  readonly quaternion: EmberArray;
  readonly gimbal: EmberArray;
  readonly thrust: EmberArray;
  /** 0 once an episode has ended. */
  readonly alive: EmberArray;
  /** Per rocket: 0 failed, 1 succeeded, 2 ran out of time. */
  readonly outcome: EmberArray;
  /** Extra [time][rocket] histories such as tilt or reward. */
  readonly channels: Record<string, EmberArray> = {};
  readonly meta: Record<string, unknown>;

  constructor({ header, arrays }: Container) {
    const take = (name: string): EmberArray => {
      const array = arrays[name];
      if (!array) throw new Error(`the snapshot has no ${name}`);
      return array;
    };
    this.time = take("time");
    this.position = take("position");
    this.quaternion = take("quaternion");
    this.gimbal = take("gimbal");
    this.thrust = take("thrust");
    this.alive = take("alive");
    this.outcome = take("outcome");
    this.count = this.outcome.length;
    for (const name in arrays) if (name.startsWith("c_")) this.channels[name.slice(2)] = arrays[name]!;
    const { arrays: _, ...meta } = header;
    this.meta = meta;
  }
}

type Loaded<T> = Query<T> & { reload: () => void };

const flightKey = (run: string, n: number, channels?: string[]): string => `flight:${run}/${n}?${channels?.join() ?? ""}`;
const loadFlight = async (run: string, n: number, channels?: string[]): Promise<Flight> => new Flight(await api.runs.flight(run, n, channels));

/** Flight `n` of a run; the first one is always the nominal flight. */
export function useFlight(run: string | null, n = 0, channels?: string[]): Loaded<Flight> {
  return useQuery(run && flightKey(run, n, channels), () => loadFlight(run!, n, channels));
}

/** The same outside a component, for what is about to be shown. */
export const fetchFlight = (run: string, n = 0): Promise<Flight> => fetchQuery(flightKey(run, n), () => loadFlight(run, n));

/** The flights recorded after an iteration of a training, and which one it is. */
export interface RecordedFlights {
  iteration: number;
  snapshot: Snapshot;
}

const snapshotKey = (run: string, iteration: number): string => `snapshot:${run}/${iteration}`;
const loadSnapshot = async (run: string, iteration: number): Promise<RecordedFlights> => ({ iteration, snapshot: new Snapshot(await api.runs.snapshot(run, iteration)) });

/** The flights after an iteration, for going through a training. Those shown last stay until the next ones are there. */
export function useSnapshot(run: string, iteration: number | null): Query<RecordedFlights> & { stale: boolean } {
  return useInStep(iteration === null ? null : snapshotKey(run, iteration), () => loadSnapshot(run, iteration!), run);
}

/** Asks for flights that will probably be looked at next. */
export function usePrefetchedSnapshot(run: string, iteration: number | null): void {
  useEffect(() => {
    if (iteration !== null) void fetchQuery(snapshotKey(run, iteration), () => loadSnapshot(run, iteration)).catch(() => {}); // it says so when it is asked for
  }, [run, iteration]);
}
