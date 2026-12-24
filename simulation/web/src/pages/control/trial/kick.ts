import type { Dispersion, MissionSpec, VehicleSpec } from "../../../api/specs";
import type { BurnFacts, JsonSchema } from "../../../api/types";
import { emptyValue, shapeOf } from "../../../form/schema";
import { interpolate, locate } from "../../../lib/sample";
import type { Design } from "../page";

/** What a controller is put to in a quick test. The wind and the starting tilt are in one plane, so that one angle tells it all. */
export interface Kick {
  /** Tilt at ignition, downwind, deg. */
  tiltDeg: number;
  /** Largest side wind of a single gust, m/s; 0 for none. */
  gust: number;
  /** When the rocket meets it, s after ignition. */
  gustTime: number;
  /** Steady wind 2 m above the ground, m/s, and how much it varies. */
  wind: number;
  turbulence: number;
}

export const FIRST_KICK: Kick = { tiltDeg: 3, gust: 4, gustTime: 1.5, wind: 0, turbulence: 0 };

/** Direction the wind comes from, and the rocket leans to the opposite one. */
const FROM = 270;
/** m; the gust fills a layer of air this thick, which a model rocket crosses within half a second. */
const LAYER = 10;

/** The burn of a flight with this kick, as a mission that Fly can go on with. `corrections`: what differs from the vehicle file. */
export function kickMission(schema: JsonSchema, vehicle: string | VehicleSpec, design: Design, kick: Kick, burn: BurnFacts, corrections: Record<string, Dispersion> = {}): MissionSpec {
  const blank = emptyValue(shapeOf(schema)) as MissionSpec;
  const { tiltDeg, gust, gustTime, wind, turbulence } = kick;
  const { environment, launch, simulation } = blank;
  return {
    ...blank, name: "kick", vehicle, controller: design.controller, estimator: design.estimator,
    environment: {
      ...environment,
      wind: { ...environment.wind, model: wind > 0 ? "power_law" : "none", speed: wind, from_deg: FROM },
      turbulence: { ...environment.turbulence, model: turbulence > 0 && wind > 0 ? "dryden" : "none", intensity: turbulence },
      gusts: gust > 0 ? [{ altitude: Number(altitudeAt(burn, gustTime).toFixed(2)), thickness: LAYER, speed: gust, from_deg: FROM }] : [],
    },
    launch: { ...launch, mode: "pad", elevation_deg: 90 - tiltDeg, azimuth_deg: FROM - 180 },
    simulation: { ...simulation, stop: "burnout", rtol: 1e-4, output_rate: 100 },
    dispersions: { enabled: true, parameters: corrections },
  };
}

/** Height on the nominal climb, m. */
const altitudeAt = ({ time, altitude }: BurnFacts, t: number): number => interpolate(altitude, 1, locate(time, t))[0]!;
