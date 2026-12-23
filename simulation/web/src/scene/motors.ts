import type { VehicleSpec } from "../api/specs";
import type { Analysis } from "../api/types";
import { componentNames } from "../state/components";

/** A motor mount as RocketModel draws it. */
export interface MotorPlacement {
  /** Name of its mesh component. */
  name: string;
  /** Index of the stage, uppermost first. */
  stage: number;
  /** Station about which a gimbal swings it, m from the tail of the assembled vehicle; null when it is fixed. */
  pivot: number | null;
  /** Lateral position of each motor in the cluster, m. */
  positions: readonly (readonly [number, number])[];
}

/** Motor mounts of a vehicle in the assembled stack. `stations` comes from its analysis. */
export function motorsOf(spec: VehicleSpec, stations: Analysis["stations"]): MotorPlacement[] {
  const names = componentNames(spec);
  return spec.stages.flatMap((stage, i) => {
    const tails = stage.body.flatMap((c) => stations[names[i]![c.name]!]?.[0] ?? []);
    const offset = tails.length ? Math.min(...tails) : 0;
    return stage.motors.map((mount) => ({
      name: names[i]![mount.name]!, stage: i, pivot: mount.gimbal ? offset + mount.gimbal.pivot : null, positions: mount.positions,
    }));
  });
}
