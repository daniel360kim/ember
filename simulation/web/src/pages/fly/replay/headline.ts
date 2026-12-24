import { MAX_TILT } from "../../../domain/figures";
import { azimuthOf, compassPoint } from "../../../domain/weather";
import { formatNumber } from "../../../lib/format";
import { displayUnit, unitLabel, type UnitMeta } from "../../../lib/units";
import type { Tone } from "../../../ui";
import { GENTLE, type FlightFacts, type Flown } from "./facts";

/** A number a flight is judged by. */
export interface Figure {
  id: string;
  label: string;
  /** Formatted, in the unit next to it. */
  value: string;
  unit: string;
  /** What puts it into perspective: "at 5.7 s", "of 5°". */
  beside?: string;
  hint?: string;
  status?: Tone;
}

const DEGREES: UnitMeta = { unit: "rad", display_unit: "deg", display_scale: 180 / Math.PI };
const GRAVITIES: UnitMeta = { unit: "m/s^2", display_unit: "g", display_scale: 1 / 9.80665 };
const SPEED: UnitMeta = { unit: "m/s" };
const METRES: UnitMeta = { unit: "m" };
const PLAIN: UnitMeta = {};

/** The main numbers of a flight, those of a steered one with what the controller did. */
export function headlineOf({ flight, mission }: Flown, { nozzle, steered, error, outcome }: FlightFacts): Figure[] {
  const s = flight.summary;
  const figure = (id: string, label: string, value: number | null | undefined, meta: UnitMeta, digits: number, more: Partial<Figure> = {}): Figure => {
    const { unit, scale } = displayUnit(meta);
    return { id, label, value: formatNumber(value == null ? null : value * scale, digits), unit: unitLabel(unit), ...more };
  };
  const [east, north] = [s.landing_east, s.landing_north];
  return [
    figure("apogee", "Apogee", s.apogee, METRES, 3, { beside: s.apogee_time == null ? undefined : `at ${formatNumber(s.apogee_time, 3)} s`, hint: "Greatest height of the centre of gravity above the pad" }),
    figure("max_speed", "Top speed", s.max_speed, SPEED, 3, { beside: s.max_mach == null ? undefined : `Mach ${formatNumber(s.max_mach, 2)}` }),
    ...(mission.launch.mode === "rail" ? [figure("rail_exit_speed", "Rail or rod", s.rail_exit_speed, SPEED, 2, { hint: "Speed when it leaves the rail or rod" })] : []),
    ...(steered
      ? [
          figure("max_tilt", "Max tilt", s.max_tilt, DEGREES, 2, { hint: MAX_TILT }),
          ...(error === null ? [] : [figure("attitude_error", "Attitude error", error, DEGREES, 2, { hint: "Largest angle between its nose and where the guidance wants it, from leaving the ground to burnout" })]),
          ...(nozzle ? [figure("nozzle", "Gimbal used", nozzle.largest, DEGREES, 2, { beside: `of ${formatNumber((nozzle.limit * 180) / Math.PI, 2)}°`, hint: "Largest deflection of one axis that the controller asked for while the motor burned", status: nozzle.atLimit > 0.05 ? "warn" : undefined })] : []),
        ]
      : [
          figure("max_acceleration", "Acceleration", s.max_acceleration, GRAVITIES, 2, { hint: "Largest one on the way up" }),
          figure("min_stability", "Static margin", s.min_stability, PLAIN, 2, { unit: "cal", hint: "Smallest one from leaving the rail, rod or pad to burnout, in diameters. One to two are usual.", status: s.min_stability != null && s.min_stability < 1 ? "warn" : undefined }),
        ]),
    ...(s.deployment_speed != null && s.deployment_speed > GENTLE && s.deployment_delay != null
      ? [figure("deployment_speed", "Opens at", s.deployment_speed, SPEED, 2, { beside: `${formatNumber(Math.abs(s.deployment_delay), 2)} s ${s.deployment_delay < 0 ? "early" : "late"}`, hint: `Speed when the first recovery device opens, and how far that is from the apogee. A thin canopy may tear from ${GENTLE} m/s on.`, status: "warn" })]
      : []),
    figure("landing_speed", "Lands at", s.landing_speed, SPEED, 2, { hint: "Speed over the ground at touchdown, sideways motion included", status: outcome === "ballistic" ? "danger" : undefined }),
    figure("drift", "From the pad", s.drift, METRES, 3, { beside: east != null && north != null && (s.drift ?? 0) > 1 ? compassPoint(azimuthOf(east, north)) : undefined, hint: "Distance of the landing point" }),
  ];
}
