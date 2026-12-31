import type { PolicyNetSpec } from "../api/specs";
import type { NetworkCost } from "../api/types";

/** What the application knows about the inside of a policy. */

export type Feature = PolicyNetSpec["observations"][number];

interface FeatureInfo {
  name: string;
  about: string;
  /** The flight computer cannot measure it. */
  missing?: boolean;
}

/** What a policy can see, the usual things first. */
export const FEATURES: Record<string, FeatureInfo> & Record<Feature, FeatureInfo> = {
  attitude_error: { name: "Tilt", about: "How far it leans from where the nose should point, about both axes" },
  body_rate: { name: "Turning rate", about: "From the gyroscope, about all three axes" },
  previous_action: { name: "Last command", about: "What it asked for one control step ago. Tells it what the nozzle is still about to do" },
  attitude_integral: { name: "Tilt over time", about: "Sum of the tilt, to push back what always pushes in the same direction" },
  burn_fraction: { name: "Share of the burn", about: "How much of the nominal burn has passed, from 0 to 1" },
  time: { name: "Time", about: "Since the launch command" },
  specific_force: { name: "Acceleration", about: "From the accelerometer, along all three axes" },
  altitude: { name: "Altitude", about: "From the barometer" },
  vertical_speed: { name: "Climb rate", about: "From barometer and accelerometer" },
  mount_rotation: { name: "Mount", about: "How far a polar mount is turned" },
  mount_attitude_error: { name: "Tilt, from the mount", about: "Tilt split into what the mount can push back as it stands, and the rest" },
  mount_body_rate: { name: "Turning rate, from the mount", about: "Turning rate, split in the same way" },
  mount_attitude_integral: { name: "Tilt over time, from the mount", about: "Tilt over time, split in the same way" },
  reference_rate: { name: "Wanted rate", about: "How fast the attitude to hold is turning. Zero while it should fly straight up" },
  velocity: { name: "Velocity", about: "Sideways as well. The flight computer cannot measure that without GPS", missing: true },
  position: { name: "Position", about: "Over the ground. The flight computer cannot measure that without GPS", missing: true },
};

export const ACTIONS: Record<PolicyNetSpec["action"], { label: string; hint: string; short: string }> = {
  gimbal: { label: "Nozzle angle", hint: "about both axes", short: "Nozzle angle" },
  gimbal_rate: { label: "Nozzle rate", hint: "smooth by itself", short: "Nozzle rate" },
  torque: { label: "Torque", hint: "as in v1", short: "Torque" },
  residual: { label: "Correction", hint: "to a controller", short: "Correction" },
  mount: { label: "Mount motion", hint: "polar mounts only", short: "Mount motion" },
};

/** The inputs of one control step by what they are about, in their order. */
export function inputsByFeature(inputs: readonly string[]): { feature: string; count: number }[] {
  const counts = new Map<string, number>();
  for (const name of inputs) {
    if (name.includes("@")) continue;
    const feature = name.split(".")[0]!;
    counts.set(feature, (counts.get(feature) ?? 0) + 1);
  }
  return [...counts].map(([feature, count]) => ({ feature, count }));
}

/** s; the control loop of the firmware runs a thousand times per second and waits for the network. */
const TICK = 1e-3;
/** Bytes that can be spared of the fast memory, which holds 512 kB. */
const MEMORY = 300_000;

/** What of a network is too much for the flight computer; null if nothing is. `fatal`: it would not work, instead of leaving little room. */
export function sizeProblem({ time, ram }: Pick<NetworkCost, "time" | "ram">): { time: boolean; memory: boolean; fatal: boolean; text: string } | null {
  const [slow, large] = [time > 0.5 * TICK, ram > MEMORY];
  if (!slow && !large) return null;
  const text = time > TICK ? "Too big for the flight computer: one command takes longer than a turn of its control loop, 1 ms." : slow ? "Big for the flight computer: one command takes more than half a turn of its control loop, 1 ms." : "Too big for the fast memory of the flight computer, which holds 512 kB for everything.";
  return { time: slow, memory: large, fatal: large || time > TICK, text };
}
