import type { ControllerSpec, JsonSchema } from "../../../api/types";
import { controllerText, CONTROLLERS, type ControllerType } from "../../../domain/controllers";
import { shapeOf, switchVariant } from "../../../form/schema";

/** The controllers to choose from, in the order in which somebody would try them. */

export interface Kind {
  id: string;
  type: ControllerType;
  name: string;
  /** What it does, in a sentence. */
  about: string;
  /** When it is the right one. */
  use: string;
}

const FIXED: Kind = {
  id: "pid", type: "pid", name: "PID",
  about: "Turns the nozzle by three fixed gains: on the tilt, on its sum and on its rate. The flight computer does this today.",
  use: "Start here. It can be tuned by hand, and its gains can be sent to the rocket.",
};
const SCHEDULED: Kind = {
  id: "pid-scheduled", type: "pid", name: "PID, scheduled",
  about: "The same PID with gains that go down when the thrust goes up, so that the rocket answers alike all the way.",
  use: "When fixed gains are too much at the thrust peak and too little at burnout. The firmware cannot do it yet.",
};

export const KINDS: readonly Kind[] = [
  FIXED,
  SCHEDULED,
  {
    id: "lqr", type: "lqr", name: "LQR",
    about: "Works out the best gains for every instant of the burn from the model of the rocket, its servo and its delay.",
    use: "When a PID runs out of margin. Mass, inertia and thrust have to be about right.",
  },
  {
    id: "indi", type: "indi", name: "INDI",
    about: "Turns the nozzle until the angular acceleration it measures is the one it wants, whatever causes the rest.",
    use: "When the aerodynamics are uncertain. It needs a gyro without much noise.",
  },
  {
    id: "mpc", type: "mpc", name: "MPC",
    about: "Plans the next half second of nozzle angles at every step, within the stops and the speed of the servo.",
    use: "When the nozzle runs into its limits. In calm flight it steers like the LQR.",
  },
  {
    id: "mppi", type: "mppi", name: "MPPI",
    about: "Tries hundreds of nozzle plans on the simulator at every step and flies the average of the best.",
    use: "To see what is possible. It is far too much work for the flight computer.",
  },
  {
    id: "policy", type: "policy", name: "Trained policy",
    about: "A neural network that has learned to steer in this simulator.",
    use: "When it beats the others in a comparison. It can be put on the flight computer.",
  },
  {
    id: "firmware", type: "firmware", name: "Firmware",
    about: "The C++ code of the flight computer itself, launch detection included, run by the simulator.",
    use: "For the last check before a launch.",
  },
];

/** Kind of a controller; null for none at all. */
export function kindOf(controller: ControllerSpec): Kind | null {
  if (controller.type === "pid") return controller.schedule === "authority" ? SCHEDULED : FIXED;
  return KINDS.find((kind) => kind.type === controller.type) ?? null;
}

/** Name of a controller of this kind, as short as in a table. */
export const kindName = (controller: ControllerSpec): string => kindOf(controller)?.name ?? CONTROLLERS[controller.type].name;

/** Kind and gains, as a name: "PID, scheduled 0.8 0.1 0.15". */
export const designText = (controller: ControllerSpec): string => ("kp" in controller ? controllerText(controller).replace(/^\S+/, kindName(controller)) : kindName(controller));

/** Another kind of controller, with every setting that both have. `schema`: of a mission. */
export function switchKind(schema: JsonSchema, kind: Kind, controller: ControllerSpec): ControllerSpec {
  const shape = shapeOf(schema);
  const field = shape.kind === "object" ? shape.fields.find((f) => f.name === "controller") : undefined;
  if (field?.shape.kind !== "union") return controller;
  const next = switchVariant(field.shape.variants.find((v) => v.id === kind.type)!, controller) as ControllerSpec;
  return next.type === "pid" ? { ...next, schedule: kind === SCHEDULED ? "authority" : "none" } : next;
}
