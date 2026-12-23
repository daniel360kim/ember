import type { MissionSpec, VehicleSpec } from "../../../api/specs";
import type { FieldError, JsonSchema, ParameterInfo, Tool } from "../../../api/types";
import { typicalDispersions } from "../../../domain/parameters";
import { emptyValue, modelShape, shapeOf } from "../../../form/schema";
import { formatNumber, plural } from "../../../lib/format";
import { windText } from "./weather";

/** A flight or a batch, for whatever vehicle is open. */
export type Mission = Omit<MissionSpec, "vehicle">;

type Controller = Mission["controller"]["type"];

export const CONTROLLERS: Record<Controller, { name: string; model: string }> = {
  none: { name: "None", model: "NoController" },
  pid: { name: "PID", model: "PidSpec" },
  lqr: { name: "LQR", model: "LqrSpec" },
  indi: { name: "INDI", model: "IndiSpec" },
  mpc: { name: "MPC", model: "MpcSpec" },
  mppi: { name: "MPPI", model: "MppiSpec" },
  policy: { name: "Trained policy", model: "PolicySpec" },
  firmware: { name: "Firmware", model: "FirmwareSpec" },
};

/** Whether a gimbal can steer it. Without one there is nothing a flight computer could do. */
export const isSteered = (vehicle: VehicleSpec): boolean => vehicle.stages.some((stage) => stage.motors.some((mount) => mount.gimbal));

const hasRecovery = (vehicle: VehicleSpec): boolean => vehicle.stages.some((stage) => stage.parts.some((part) => part.type === "parachute" || part.type === "streamer"));

/** The usual rod is 1.8 m long. For a vehicle that is not much shorter, a rail of twice its length. */
const guideFor = (length: number | null): number => (length === null || length < 1.3 ? 1.8 : Math.round(20 * length) / 10);

/**
 * Settings with which any vehicle can be flown at once: a light breeze, and for a steered one the
 * controller and the attitude filter of the flight computer. The others lean a little into the wind.
 */
export function defaultMission(schema: JsonSchema, vehicle: VehicleSpec, length: number | null): Mission {
  const { vehicle: _, ...blank } = emptyValue(shapeOf(schema)) as MissionSpec;
  const wind = { ...blank.environment.wind, model: "power_law" as const, speed: 2.5 };
  const launch = { ...blank.launch, mode: "rail" as const, rail_length: guideFor(length) };
  const common = { ...blank, name: "", dispersions: { enabled: true, parameters: {} } };
  if (!isSteered(vehicle)) return { ...common, environment: { ...blank.environment, wind }, launch: { ...launch, elevation_deg: 85, azimuth_deg: wind.from_deg } };
  return {
    ...common,
    environment: { ...blank.environment, wind, turbulence: { ...blank.environment.turbulence, model: "dryden", intensity: 0.15 } },
    launch,
    controller: emptyValue(modelShape(schema, "PidSpec")) as Mission["controller"],
    estimator: { ...blank.estimator, type: "mahony" },
  };
}

/** The part of the settings this vehicle can use. The rest stays in the form for when it has a gimbal again. */
export function forVehicle(mission: Mission, vehicle: VehicleSpec): Mission {
  return isSteered(vehicle) ? mission : { ...mission, controller: { type: "none" }, estimator: { ...mission.estimator, type: "truth" } };
}

/** Groups of episode parameters that make a difference to this flight. */
export function variableGroups(mission: Mission, vehicle: VehicleSpec): string[] {
  const steered = isSteered(vehicle) && mission.controller.type !== "none";
  return [
    "motor", ...(steered ? ["gimbal"] : []), "mass", "aero", "air", "launch", ...(hasRecovery(vehicle) ? ["recovery"] : []),
    ...(steered && mission.estimator.type !== "truth" ? ["sensor"] : []),
  ];
}

export const FLIGHTS = 200;

/** Turns one flight into a batch of `flights`, or back. What varies is kept, and starts as everything that matters. */
export function withFlights(mission: Mission, flights: number, vehicle: VehicleSpec, parameters: readonly ParameterInfo[]): Mission {
  if (flights === 1 || Object.keys(mission.dispersions.parameters).length > 0) return { ...mission, flights };
  const groups = variableGroups(mission, vehicle);
  return { ...mission, flights, dispersions: { enabled: true, parameters: typicalDispersions(parameters.filter((p) => groups.includes(p.group))) } };
}

/** Whether a mistake belongs to this part of the document. */
export const isUnder = (path: string, root: string): boolean => path === root || path.startsWith(`${root}.`);

/** What would only come out when the job starts, by the place in the form. */
export function problemsOf(mission: Mission, vehicle: VehicleSpec, tools: Partial<Record<Tool, boolean>>): FieldError[] {
  const { controller, estimator, guidance, environment, dispersions, flights } = forVehicle(mission, vehicle);
  const found: FieldError[] = [];
  const at = (path: string, message: string) => found.push({ path, message });
  if (controller.type === "policy" && !controller.checkpoint) at("controller.checkpoint", "Choose the training it comes from");
  if (controller.type === "firmware" && tools.compiler === false) at("controller", "The firmware has to be compiled for this computer, which has no C++ compiler. Install g++ or clang");
  if (controller.type !== "none") {
    if (guidance.type === "return_to_pad" && estimator.type === "mahony") at("guidance.type", "Needs the position over the ground, which the Mahony filter does not know. The Kalman filter does");
    if (guidance.type === "attitude_profile") {
      const times = guidance.profile.map((knot) => knot.time);
      if (times.length === 0) at("guidance.profile", "Add at least one attitude");
      else if (times.some((t) => t === null)) at("guidance.profile", "Every attitude needs a time");
      else if (times.some((t, i) => i > 0 && t <= times[i - 1]!)) at("guidance.profile", "The times have to increase");
    }
  }
  const { atmosphere, wind, gusts } = environment;
  gusts.forEach((gust, i) => gust.altitude === null && at(`environment.gusts.${i}.altitude`, "Say where it starts"));
  if ((atmosphere.model === "profile" || wind.model === "profile") && atmosphere.profile.length < 2) at("environment.atmosphere", "There is no weather yet. Load it, or set the wind by hand");
  if (wind.model === "log" && wind.reference_height <= wind.roughness_length) at("environment.wind.reference_height", "Must be above the roughness length");
  if (flights > 1) {
    for (const [name, { distribution, low, high }] of Object.entries(dispersions.parameters)) {
      const highs = [high ?? low].flat();
      if (distribution !== "fixed" && [low].flat().some((v, i) => (highs[i] ?? highs[0]!) < v)) at(`dispersions.parameters.${name}.high`, "Lies below the lower limit");
    }
  }
  return found;
}

/** Name of the run while nobody has given it one: what, how many, how and in what wind. */
export function suggestedName(mission: Mission, vehicle: VehicleSpec): string {
  const { controller, flights, environment } = forVehicle(mission, vehicle);
  const gains = "kp" in controller ? ` ${[controller.kp, controller.ki, controller.kd].map((gain) => formatNumber(gain, 3)).join(" ")}` : "";
  const steering = !isSteered(vehicle) ? [] : [controller.type === "none" ? "unsteered" : CONTROLLERS[controller.type].name.replace(/^[A-Z](?=[a-z])/, (first) => first.toLowerCase()) + gains];
  return [vehicle.name, ...(flights > 1 ? [plural(flights, "flight")] : []), ...steering, windText(environment)].join(", ");
}

/** "1.8 m rail or rod, 5° towards W" */
export function launchText({ launch }: Mission, direction: (deg: number) => string): string {
  const { mode, rail_length: length, elevation_deg: elevation, azimuth_deg: azimuth } = launch;
  const from = { rail: `${formatNumber(length, 3)} m rail or rod`, pad: "Pad", free: "In the air" }[mode];
  return `${from}, ${elevation >= 89.95 ? "vertical" : `${formatNumber(90 - elevation, 3)}° towards ${direction(azimuth)}`}`;
}
