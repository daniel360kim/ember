import type { VehicleSpec } from "../../../api/specs";
import type { Analysis } from "../../../api/types";
import { meshBox, motorsOf, type MotorPlacement } from "../../../scene";
import type { VehicleMesh } from "../../../state/vehicle";
import type { Build } from "./CrowdObject";

/** What a rocket of the crowd looks like, and where it has its engine. */
export interface Shape {
  mesh: VehicleMesh;
  motors: MotorPlacement[];
  length: number;
  diameter: number;
  build: Build;
}

export function shapeOf(vehicle: VehicleSpec, mesh: VehicleMesh, analysis: Analysis): Shape {
  const motors = motorsOf(vehicle, analysis.stations);
  const steered = motors.find((m) => m.pivot !== null) ?? motors.at(-1);
  const component = mesh.components.find((c) => c.name === steered?.name);
  const tail = meshBox(mesh).min.z;
  const burn = Math.max(0.1, ...analysis.motors.map((m) => m.burn_time));
  const { loaded, empty } = analysis.cg;
  const own = analysis.motors.find((m) => m.mount === steered?.name) ?? analysis.motors[0];
  const exit = component ? meshBox({ components: [component] }).min.z : tail;
  return {
    mesh, motors, length: analysis.length, diameter: analysis.diameter,
    build: {
      cg: (time) => loaded + (empty - loaded) * Math.min(1, Math.max(0, time / burn)),
      pivot: steered?.pivot ?? exit,
      exit,
      // Several motors are drawn as one that is as large as all of them.
      nozzleRadius: own ? 0.35 * own.diameter * Math.sqrt(own.count) : 0.2 * analysis.diameter,
    },
  };
}
