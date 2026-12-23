import type { Atmosphere, EnvironmentSpec } from "../../../api/specs";
import type { AtmosphereProfile } from "../../../api/types";
import { formatNumber } from "../../../lib/format";

/** Wind, compass and air in the words of somebody at the field. */

const POINTS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"];

/** "WSW" for 247 degrees. */
export const compassPoint = (deg: number): string => POINTS[Math.round((((deg % 360) + 360) % 360) / 22.5) % 16]!;

/** Compass direction that a vector points to, degrees from 0 to 360. */
export const azimuthOf = (east: number, north: number): number => ((Math.atan2(east, north) * 180) / Math.PI + 360) % 360;

const speedText = (speed: number): string => `${formatNumber(speed, 2)} m/s`;

/** The wind in a few words: "2.5 m/s from W". */
export function windText({ wind, atmosphere }: EnvironmentSpec): string {
  if (wind.model === "profile") return atmosphere.source.startsWith("Open-Meteo") ? "forecast" : "sounding";
  if (wind.model === "none" || wind.speed === 0) return "still air";
  return `${speedText(wind.speed)} from ${compassPoint(wind.from_deg)}`;
}

/** Everything about the weather that is not as usual, for the closed part of the form. */
export function weatherText(environment: EnvironmentSpec): string {
  const { turbulence, gusts, atmosphere } = environment;
  const wind = windText(environment);
  return [
    wind.charAt(0).toUpperCase() + wind.slice(1),
    turbulence.model === "none" ? "" : turbulence.sigma !== null ? `${speedText(turbulence.sigma)} turbulence` : `${formatNumber(100 * turbulence.intensity, 2)} % turbulence`,
    gusts.length === 1 ? "a gust" : gusts.length > 1 ? `${gusts.length} gusts` : "",
    atmosphere.model === "offset" ? "measured air" : "",
  ].filter(Boolean).join(", ");
}

export type WeatherSource = "hand" | "forecast" | "sounding";

export function sourceOf({ atmosphere, wind }: EnvironmentSpec): WeatherSource {
  if (atmosphere.model !== "profile" && wind.model !== "profile") return "hand";
  return atmosphere.source.startsWith("Open-Meteo") ? "forecast" : "sounding";
}

/** Flies in an imported atmosphere and its wind. */
export const withWeather = (environment: EnvironmentSpec, atmosphere: Atmosphere): EnvironmentSpec => ({
  ...environment,
  atmosphere: { ...environment.atmosphere, ...atmosphere, model: "profile" },
  wind: { ...environment.wind, model: "profile" },
});

/** The site with some of its figures changed. The name it has at first is only true of the place it is at first. */
export const siteWith = (site: EnvironmentSpec["site"], changes: Partial<EnvironmentSpec["site"]>): EnvironmentSpec["site"] => ({ ...site, ...(site.name === "sea level" && { name: "launch site" }), ...changes });

/** Back to wind set by hand. Speed and direction start as the imported ones at the ground, whose levels are kept for later. */
export function byHand(environment: EnvironmentSpec): EnvironmentSpec {
  if (sourceOf(environment) === "hand") return environment;
  const lowest = environment.atmosphere.profile[0];
  const speed = lowest ? Number(Math.hypot(lowest.wind_east, lowest.wind_north).toFixed(1)) : environment.wind.speed;
  const from = lowest && speed > 0 ? Math.round(azimuthOf(-lowest.wind_east, -lowest.wind_north)) : environment.wind.from_deg;
  return {
    ...environment,
    atmosphere: { ...environment.atmosphere, model: "standard" },
    wind: { ...environment.wind, model: speed > 0 ? "power_law" : "none", speed, from_deg: from, reference_height: lowest ? 10 : environment.wind.reference_height },
  };
}

/** m; levels start a few metres above the ground they were measured from. */
const NEAR = 60;

/**
 * Where the ground is, according to the lowest level of an imported profile, when the site says
 * something else. Flying from sea level through air measured at 1600 m would be wrong by a fifth.
 */
export function groundMismatch({ atmosphere, site }: EnvironmentSpec): number | null {
  const lowest = atmosphere.model === "profile" ? atmosphere.profile[0]?.altitude : undefined;
  if (lowest === undefined || Math.abs(lowest - site.elevation) <= NEAR) return null;
  return Math.max(0, Math.round(atmosphere.source.startsWith("Open-Meteo") ? lowest - 10 : lowest));
}

/** Air at one height above the ground, read off a profile. */
export interface AirReading {
  height: number;
  /** m/s */
  wind: number;
  /** Compass direction it comes from, deg. */
  from: number;
  /** Standard deviation of the gusts, m/s. */
  sigma: number;
  temperature: number;
  density: number;
}

export function airAt(profile: AtmosphereProfile, height: number): AirReading {
  const { altitude } = profile;
  const z = altitude[0]! + height;
  const next = altitude.findIndex((a) => a >= z);
  const i = next < 0 ? altitude.length - 1 : Math.max(next, 1);
  const f = Math.min(1, Math.max(0, (z - altitude[i - 1]!) / (altitude[i]! - altitude[i - 1]!)));
  const read = (values: number[]) => values[i - 1]! + (values[i]! - values[i - 1]!) * f;
  const [east, north] = [read(profile.wind_east), read(profile.wind_north)];
  return { height, wind: Math.hypot(east, north), from: azimuthOf(-east, -north), sigma: read(profile.sigma), temperature: read(profile.temperature), density: read(profile.density) };
}

const TOPS = [50, 100, 200, 500, 1000, 2000, 5000, 10_000];

/** Height up to which a profile is worth looking at for a rocket that gets to `apogee`. */
export const topFor = (apogee: number): number => TOPS.find((top) => top >= 1.1 * apogee) ?? TOPS.at(-1)!;
