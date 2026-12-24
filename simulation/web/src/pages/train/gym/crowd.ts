import { formatFixed, formatNumber } from "../../../lib/format";
import { locate } from "../../../lib/sample";
import type { Vec3 } from "../../../scene";
import type { Snapshot } from "../../../state/flights";

/**
 * The flights of an evaluation as one crowd in the air. The simulator records every flight from its own
 * beginning. Here they share the clock of the motor, so that a rocket that began in the middle of the burn
 * joins the others at their height, and everybody has the same thrust and speed at the same time.
 */
export interface Crowd {
  snapshot: Snapshot;
  count: number;
  /** When each rocket joins and when its episode was over, s since the ignition command. */
  start: Float64Array;
  end: Float64Array;
  /** Number of the last sample before its episode was over. */
  last: Int32Array;
  /** The last one is over by then. */
  duration: number;
  /** Rockets by when they join. The first ones stand in the middle of the grid. */
  order: Int32Array;
  /** How each one moved at the end of its episode: velocity in m/s, and the turn per second as a rotation vector in body axes. */
  velocity: Float32Array;
  spin: Float32Array;
  /** It comes down to the ground instead of climbing away from it. */
  landing: boolean;
}

/** How an episode ended, as the simulator numbers it. */
export const LOST = 0;
export const HELD = 1;

/** Samples over which the last motion is measured. Neighbouring ones differ by less than their rounding. */
const REACH = 3;

export function crowdOf(snapshot: Snapshot): Crowd {
  const { count, time, alive, position, quaternion, channels, meta } = snapshot;
  const clock = channels.flight_time;
  const start = Float64Array.from({ length: count }, (_, n) => clock?.[n] ?? 0);
  const last = new Int32Array(count);
  const end = new Float64Array(count);
  const velocity = new Float32Array(3 * count);
  const spin = new Float32Array(3 * count);
  for (let n = 0; n < count; n++) {
    let k = time.length - 1;
    while (k > 0 && !alive[k * count + n]) k--;
    last[n] = k;
    end[n] = start[n]! + time[k]!;
    const before = Math.max(0, k - REACH);
    const span = time[k]! - time[before]!;
    if (span <= 0) continue;
    const [a, b] = [before * count + n, k * count + n];
    for (let i = 0; i < 3; i++) velocity[3 * n + i] = (position[3 * b + i]! - position[3 * a + i]!) / span;
    spin.set(turnBetween(quaternion, a, b).map((v) => v / span), 3 * n);
  }
  const order = Int32Array.from({ length: count }, (_, n) => n).sort((a, b) => start[a]! - start[b]! || a - b);
  return { snapshot, count, start, end, last, duration: end.reduce((a, b) => Math.max(a, b), 0), order, velocity, spin, landing: meta.task === "landing" };
}

/** Rotation vector in body axes that takes attitude `a` to attitude `b`, both numbers of a row. */
function turnBetween(q: ArrayLike<number>, a: number, b: number): Vec3 {
  const [ax, ay, az, aw] = [-q[4 * a]!, -q[4 * a + 1]!, -q[4 * a + 2]!, q[4 * a + 3]!];
  const [bx, by, bz, bw] = [q[4 * b]!, q[4 * b + 1]!, q[4 * b + 2]!, q[4 * b + 3]!];
  const w = aw * bw - ax * bx - ay * by - az * bz;
  const v: Vec3 = [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw];
  const size = Math.hypot(...v);
  if (size < 1e-9) return [0, 0, 0];
  const angle = 2 * Math.atan2(size, Math.abs(w)) * (w < 0 ? -1 : 1);
  return v.map((c) => (c / size) * angle) as Vec3;
}

// --- one rocket at one time --------------------------------------------------------------------------

/** What a rocket is doing. "waiting" ones have not joined yet, "lost" ones fall out of the crowd, and "held" ones have come to the end of the burn upright. */
export type Phase = "waiting" | "flying" | "lost" | "held" | "timeout";

export interface RocketState {
  phase: Phase;
  /** Of the centre of mass, m from its own pad. */
  position: Vec3;
  quaternion: [number, number, number, number];
  gimbal: [number, number];
  /** N */
  thrust: number;
  /** 1, or less while a lost rocket leaves the picture. */
  size: number;
}

const GRAVITY = 9.81;
/** Seconds that a lost rocket is seen falling, and in which it then disappears. */
const FALL = 1.5;
const FADE = 0.4;
/** Height at which a wreck comes to rest, m. */
const RESTING = 0.05;

const endingOf = (outcome: number): Phase => (outcome === LOST ? "lost" : outcome === HELD ? "held" : "timeout");

/** State of rocket `n` at a time of the common clock. Writes into `into`, because this runs a thousand times per frame. */
export function stateAt(crowd: Crowd, n: number, time: number, into: RocketState): RocketState {
  const { snapshot, count, start, end, last } = crowd;
  const own = time - start[n]!;
  if (own < 0) {
    into.phase = "waiting";
    into.size = 0;
    return into;
  }
  const since = time - end[n]!;
  if (since <= 0) {
    const at = locate(snapshot.time, own);
    const [k, f] = at.index >= last[n]! ? [last[n]!, 0] : [at.index, at.fraction];
    const a = k * count + n;
    const b = f > 0 ? a + count : a;
    const { position: p, quaternion: q, gimbal: g, thrust } = snapshot;
    for (let i = 0; i < 3; i++) into.position[i] = p[3 * a + i]! + (p[3 * b + i]! - p[3 * a + i]!) * f;
    blend(q, 4 * a, 4 * b, f, into.quaternion);
    for (let i = 0; i < 2; i++) into.gimbal[i] = g[2 * a + i]! + (g[2 * b + i]! - g[2 * a + i]!) * f;
    into.thrust = thrust[a]! + (thrust[b]! - thrust[a]!) * f;
    into.phase = "flying";
    into.size = 1;
    return into;
  }
  afterwards(crowd, n, since, into);
  return into;
}

function blend(q: ArrayLike<number>, a: number, b: number, f: number, into: number[]): void {
  const dot = q[a]! * q[b]! + q[a + 1]! * q[b + 1]! + q[a + 2]! * q[b + 2]! + q[a + 3]! * q[b + 3]!;
  const g = dot < 0 ? -f : f;
  let sum = 0;
  for (let i = 0; i < 4; i++) {
    into[i] = q[a + i]! * (1 - f) + q[b + i]! * g;
    sum += into[i]! ** 2;
  }
  const norm = 1 / Math.sqrt(sum || 1);
  for (let i = 0; i < 4; i++) into[i]! *= norm;
}

/**
 * Once an episode is over nobody simulates the rocket any more. It goes on as it was moving, without thrust
 * and air: the lost ones tumble and fall, the others coast. One that has landed stays where it is.
 */
function afterwards({ snapshot, count, last, velocity, spin, landing }: Crowd, n: number, since: number, into: RocketState): void {
  const { position: p, quaternion: q, outcome } = snapshot;
  const row = last[n]! * count + n;
  into.phase = endingOf(outcome[n]!);
  into.gimbal[0] = into.gimbal[1] = into.thrust = 0;
  const falls = into.phase === "lost";
  into.size = falls ? Math.max(0, Math.min(1, (FALL - since) / FADE)) : 1;
  const still = landing && !falls;
  const drop = still ? 0 : 0.5 * GRAVITY * since ** 2;
  for (let i = 0; i < 3; i++) into.position[i] = p[3 * row + i]! + (still ? 0 : velocity[3 * n + i]! * since);
  into.position[2] = Math.max(RESTING, into.position[2]! - drop);
  const [wx, wy, wz] = falls ? [spin[3 * n]! * since, spin[3 * n + 1]! * since, spin[3 * n + 2]! * since] : [0, 0, 0];
  const angle = Math.hypot(wx, wy, wz);
  const s = angle > 1e-9 ? Math.sin(angle / 2) / angle : 0.5;
  const [x, y, z, w] = [wx * s, wy * s, wz * s, Math.cos(angle / 2)];
  const [ax, ay, az, aw] = [q[4 * row]!, q[4 * row + 1]!, q[4 * row + 2]!, q[4 * row + 3]!];
  into.quaternion[0] = aw * x + ax * w + ay * z - az * y;
  into.quaternion[1] = aw * y - ax * z + ay * w + az * x;
  into.quaternion[2] = aw * z + ax * y - ay * x + az * w;
  into.quaternion[3] = aw * w - ax * x - ay * y - az * z;
}

export const blankState = (): RocketState => ({ phase: "waiting", position: [0, 0, 0], quaternion: [0, 0, 0, 1], gimbal: [0, 0], thrust: 0, size: 0 });

/** Value of a recorded history of rocket `n`; NaN while it is not flying. */
export function readChannel(crowd: Crowd, values: ArrayLike<number>, n: number, time: number): number {
  const { snapshot, count, start, end, last } = crowd;
  if (time < start[n]! || time > end[n]!) return NaN;
  const { index, fraction } = locate(snapshot.time, time - start[n]!);
  if (index >= last[n]!) return values[last[n]! * count + n]!;
  const a = values[index * count + n]!;
  return a + (values[(index + 1) * count + n]! - a) * fraction;
}

/** What becomes of rocket `n`: "lost at 1.24 s", "held to burnout" */
export function endingText({ snapshot, end, landing }: Crowd, n: number): string {
  const phase = endingOf(snapshot.outcome[n]!);
  if (phase === "lost") return `${landing ? "crashes" : "lost"} at ${formatFixed(end[n]!, 2)} s`;
  if (phase === "held") return landing ? "lands safely" : "held to burnout";
  return `still in the air after ${formatNumber(end[n]!, 3)} s`;
}

// --- the crowd at one time -----------------------------------------------------------------------------

interface Tally {
  waiting: number;
  flying: number;
  lost: number;
  held: number;
  timeout: number;
}

/** How many rockets are doing what. */
export function tallyAt({ snapshot, count, start, end }: Crowd, time: number): Tally {
  const tally: Tally = { waiting: 0, flying: 0, lost: 0, held: 0, timeout: 0 };
  for (let n = 0; n < count; n++) tally[time < start[n]! ? "waiting" : time <= end[n]! ? "flying" : endingOf(snapshot.outcome[n]!)]++;
  return tally;
}

// --- places ----------------------------------------------------------------------------------------------

/**
 * Places on a square grid, m, the nearest to its middle first. The first rocket stands on the origin, where the
 * launch site has its pad.
 */
export function gridPlaces(count: number, spacing: number): [number, number][] {
  const side = Math.ceil(Math.sqrt(count));
  const middle = (side - 1) / 2;
  const cells = Array.from({ length: side * side }, (_, i): [number, number] => [(i % side) - middle, Math.floor(i / side) - middle]);
  // Squares fill up one after the other, each from the south round to the east.
  const ring = ([x, y]: [number, number]) => Math.max(Math.abs(x), Math.abs(y));
  const turn = ([x, y]: [number, number]) => (Math.atan2(x, -y) + 2 * Math.PI) % (2 * Math.PI);
  cells.sort((a, b) => ring(a) - ring(b) || turn(a) - turn(b));
  const [x0, y0] = cells[0] ?? [0, 0];
  return cells.slice(0, count).map(([x, y]) => [(x - x0) * spacing, (y - y0) * spacing]);
}

/** Where every rocket has its pad, two numbers each: on a grid in the order in which they join, or all on the same one. */
export function placesOf({ count, order }: Pick<Crowd, "count" | "order">, spacing: number | null): Float32Array {
  const places = new Float32Array(2 * count);
  if (spacing !== null) gridPlaces(count, spacing).forEach((place, rank) => places.set(place, 2 * order[rank]!));
  return places;
}

/** Points in time at which the way of the crowd as a whole is computed, and rockets that are asked. */
const STATIONS = 120;
const ASKED = 200;

/** Where the crowd as a whole is at a time, m from the pad: the middle of those that are flying, without the jumps when some of them leave. */
export function centreLine(crowd: Crowd): (time: number) => Vec3 {
  const { count, duration } = crowd;
  const step = Math.max(1, Math.floor(count / ASKED));
  const state = blankState();
  const points: Vec3[] = [];
  for (let i = 0; i < STATIONS; i++) {
    const flying: [number[], number[], number[]] = [[], [], []];
    for (let n = 0; n < count; n += step) if (stateAt(crowd, n, (duration * i) / (STATIONS - 1), state).phase === "flying") state.position.forEach((v, k) => flying[k]!.push(v));
    points.push(flying[0].length > 0 ? (flying.map(median) as Vec3) : (points.at(-1) ?? [0, 0, 0]));
  }
  const smooth = points.map((_, i) => {
    const near = points.slice(Math.max(0, i - 5), i + 6);
    return [0, 1, 2].map((k) => near.reduce((sum, p) => sum + p[k]!, 0) / near.length) as Vec3;
  });
  return (time) => {
    const at = duration > 0 ? Math.min(Math.max(time / duration, 0), 1) * (STATIONS - 1) : 0;
    const i = Math.min(Math.floor(at), STATIONS - 2);
    return [0, 1, 2].map((k) => smooth[i]![k]! + (smooth[i + 1]![k]! - smooth[i]![k]!) * (at - i)) as Vec3;
  };
}

function median(values: number[]): number {
  values.sort((a, b) => a - b);
  return values[values.length >> 1]!;
}
