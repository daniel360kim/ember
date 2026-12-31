import { percentile } from "@studio/lib/sample";
import type { Tone } from "@studio/ui";
import { digits, QUANTITIES, type QuantityName } from "@/domain/format";
import { firstAt, type Columns } from "@/live";
import { beganAt, type Flown } from "./legs";

/** A value and when it was reached. */
interface Peak {
  value: number;
  t: number;
}

export interface NozzleUse {
  /** The largest angle while the motor burned, deg: of one axis, or in any direction when `round`. */
  largest: number;
  /** Where it was held back, deg, or null when it never was. */
  limit: number | null;
  /** The limit is the same in every direction, as in a polar mount. */
  round: boolean;
  /** How long it was at its limit while the motor burned, s. */
  atLimit: number;
}

export interface Facts {
  highest: Peak | null;
  fastest: Peak | null;
  /** How long the motor burned, s. */
  burn: number | null;
  tilt: Peak | null;
  /** Largest tilt while the motor burned. */
  tiltUnderPower: Peak | null;
  acceleration: Peak | null;
  nozzle: NozzleUse | null;
  /** How fast it came down under the parachute, m/s. */
  sink: number | null;
}

type Row = (name: string, i: number) => number;

function largest(t: ArrayLike<number>, from: number, to: number, value: (i: number) => number): Peak | null {
  let peak: Peak | null = null;
  for (let i = from; i < to; i++) {
    const v = value(i);
    if (v > (peak?.value ?? -Infinity)) peak = { value: v, t: t[i]! };
  }
  return peak;
}

/** Steps in which the angles of the nozzle are recorded, and a little more. */
const SAME = 0.015;
/** A curve stays at its highest point for a moment, too, s; one that is cut off stays longer. */
const HELD = 0.06;
/** Limits below this, deg, make no sense; a nozzle that hardly moves is no nozzle at its limit. */
const LEAST_LIMIT = 1;
/** A pause between two rows longer than this, s, is a gap. */
const GAP = 0.5;

/** How long a value was within a hair of `top` in all, and the longest time without a break. */
function timeAt(t: ArrayLike<number>, from: number, to: number, top: number, value: (i: number) => number): { total: number; longest: number } {
  let [total, longest, run] = [0, 0, 0];
  for (let i = from; i < to; i++) {
    const dt = i + 1 < t.length ? t[i + 1]! - t[i]! : 0;
    if (value(i) >= top - SAME && dt < GAP) {
      run += dt;
      total += dt;
      longest = Math.max(longest, run);
    } else run = 0;
  }
  return { total, longest };
}

/**
 * How far the nozzle was used in the rows up to `burned`. The file does not say what the limit was, but it shows: a command that is
 * held back stays at exactly the same angle, on one axis or in every direction. That is looked for in all rows up to `to`, because the
 * controller goes on without the motor, and then it often asks for too much.
 */
export function nozzleUse(t: ArrayLike<number>, from: number, burned: number, to: number, x: (i: number) => number, y: (i: number) => number): NozzleUse | null {
  const axis = (i: number) => Math.max(Math.abs(x(i)), Math.abs(y(i)));
  const radius = (i: number) => Math.hypot(x(i), y(i));
  const [most, reach] = [largest(t, from, to, axis), largest(t, from, to, radius)];
  if (!most || !reach) return null;
  const [square, circle] = [timeAt(t, from, to, most.value, axis), timeAt(t, from, to, reach.value, radius)];
  // In the corner of a square both stand still, on the rim of a circle only the radius does.
  const round = circle.total > square.total;
  const [top, held, angle] = round ? [reach.value, circle, radius] : [most.value, square, axis];
  const limited = top >= LEAST_LIMIT && held.longest >= HELD;
  return {
    largest: largest(t, from, burned, limited ? angle : axis)?.value ?? 0,
    limit: limited ? Math.round(top * 20) / 20 : null, round: limited && round, atLimit: limited ? timeAt(t, from, burned, top, angle).total : 0,
  };
}

/** What the rows say about the flight: up to the highest point for everything that the parachute would drown out. */
export function factsOf({ rows, phases, launched, start, end }: Flown): Facts {
  const t = rows.column("t") ?? [];
  const at: Row = (name, i) => rows.column(name)?.[i] ?? NaN;
  const [from, to] = launched ? [firstAt(t, 0), firstAt(t, end)] : [firstAt(t, start), t.length];
  const highest = largest(t, from, to, (i) => at("altitude", i));
  const burnout = launched ? beganAt(phases, "COAST", "APOGEE", "DESCENT", "LANDED") : null;
  const apogee = beganAt(phases, "APOGEE", "DESCENT", "LANDED") ?? end;
  // What comes after the highest point says nothing about the steering, and a parachute that opens jerks.
  const up = launched ? firstAt(t, highest?.t ?? end) : to;
  // Nothing was heard of the burnout: the link was lost, and what came before is all there is.
  const burned = launched ? firstAt(t, burnout ?? apogee) : to;
  const [descent, landed] = [beganAt(phases, "DESCENT"), beganAt(phases, "LANDED")];
  return {
    highest,
    fastest: launched ? largest(t, from, to, (i) => at("climb", i)) : null,
    burn: launched && beganAt(phases, "BOOST") !== null ? burnout : null,
    tilt: largest(t, from, up, (i) => at("tilt", i)),
    tiltUnderPower: launched ? largest(t, from, burned, (i) => at("tilt", i)) : null,
    acceleration: largest(t, from, up, (i) => Math.hypot(at("accel_x", i), at("accel_y", i), at("accel_z", i))),
    nozzle: nozzleUse(t, from, burned, launched ? firstAt(t, apogee) : to, (i) => at("gimbal_x", i), (i) => at("gimbal_y", i)),
    sink: descent === null || !highest ? null : sinkRate(rows, firstAt(t, descent), firstAt(t, landed ?? end), highest.value),
  };
}

/** The usual speed on the way down. The board notices the landing late, so what is near the ground does not count. */
function sinkRate(rows: Columns, from: number, to: number, highest: number): number | null {
  const [altitude, climb] = [rows.column("altitude"), rows.column("climb")];
  if (!altitude || !climb) return null;
  const speeds: number[] = [];
  for (let i = from; i < to; i++) if (altitude[i]! > 0.15 * highest) speeds.push(-climb[i]!);
  return speeds.length > 10 ? percentile(speeds.sort((a, b) => a - b), 50) : null;
}

/** A number a flight is judged by, ready to be shown. */
export interface Figure {
  id: string;
  label: string;
  value: string;
  unit: string;
  beside?: string;
  hint: string;
  status?: Tone;
}

function figure(id: string, label: string, value: number | null | undefined, of: QuantityName, hint: string, more: Partial<Figure> = {}): Figure {
  return { id, label, value: digits(value, of), unit: QUANTITIES[of].unit, hint, ...more };
}

const moment = (peak: Peak | null): string | undefined => (peak ? `at ${digits(peak.t, "seconds")} s` : undefined);

export function figuresOf(flown: Flown, facts: Facts): Figure[] {
  const { highest, fastest, burn, tilt, tiltUnderPower, acceleration, nozzle, sink } = facts;
  if (!flown.launched) {
    return [
      figure("seconds", "Duration", flown.last - flown.first, "seconds", "How long the recording is"),
      figure("tilt", "Largest tilt", tilt?.value, "angle", "Largest angle between the rocket and the vertical", { beside: moment(tilt) }),
      figure("acceleration", "Acceleration", acceleration?.value, "accel", "The largest one. At rest it is 1 g.", { beside: moment(acceleration) }),
      figure("nozzle", "Nozzle used", nozzle?.largest, "nozzle", "Largest angle that the nozzle was told to take"),
    ];
  }
  const limit = nozzle?.limit ?? null;
  const share = nozzle && burn ? Math.round((100 * nozzle.atLimit) / burn) : null;
  return [
    figure("highest", "Highest point", highest?.value, "altitude", "Above the place where the altitude was set to zero"),
    figure("top", "Time to top", highest?.t, "seconds", "From the launch to the highest point"),
    figure("fastest", "Fastest climb", fastest?.value, "climb", "Largest vertical speed, worked out from the altitude over half a second", { beside: moment(fastest) }),
    figure(
      "burn", "Motor burn", burn, "seconds",
      burn === null ? "The recording does not show both ends of the burn" : "From the launch until the flight computer noticed the burnout",
    ),
    figure("tilt", "Largest tilt", tilt?.value, "angle", "Largest angle between the rocket and the vertical on the way up, and while the motor burned", {
      beside: tiltUnderPower && tilt && tiltUnderPower.value < tilt.value - 0.05 ? `${digits(tiltUnderPower.value, "angle")}° in burn` : moment(tilt),
    }),
    figure("acceleration", "Acceleration", acceleration?.value, "accel", "The largest one on the way up. At rest it is 1 g.", { beside: moment(acceleration) }),
    figure("nozzle", "Nozzle used", nozzle?.largest, "nozzle", "Largest angle that the controller asked for while the motor burned", {
      beside: limit === null ? undefined : `of ${digits(limit, "servo")}°`,
    }),
    figure(
      "limit", "At its limit", nozzle?.atLimit, "seconds",
      "How long the controller asked for more than the nozzle may do while the motor burned. The limit is read off the curve, which is cut off there.",
      { beside: share ? `${share} % of burn` : undefined, status: share !== null && share >= 5 ? "warn" : undefined },
    ),
    figure("sink", "Descent", sink, "climb", "Usual speed on the way down. Under the parachute it is steady."),
  ];
}
