import type { MountKind } from "@/api/types";
import { clamp, type NozzleServoName, type Numbers } from "./arithmetic";

/** The steps of a calibration, in order. */
export type What = "prepare" | "marks" | "horn" | "straight" | "travel" | "limits" | "ends" | "along" | "turn" | "save" | "steering" | "stowed" | "released" | "test" | "done";

export interface Step {
  /** "j6.travel", "save". */
  id: string;
  what: What;
  servo?: NozzleServoName;
  /** In the list of the steps. */
  title: string;
  group: string;
}

/** What each servo of the nozzle does. The station uses the same names. */
export const SERVO_NAMES: Record<MountKind, Record<NozzleServoName, string>> = {
  xy: { j6: "Nozzle X (J6)", j7: "Nozzle Y (J7)" },
  polar: { j6: "Rotation (J6)", j7: "Tilt (J7)" },
};

const step = (what: What, group: string, title: string, servo?: NozzleServoName): Step => ({ id: servo ? `${servo}.${what}` : what, what, servo, title, group });

const deflecting = (group: string, servo: NozzleServoName): Step[] => [
  step("horn", group, "Horn", servo),
  step("straight", group, "Straight", servo),
  step("travel", group, "Travel", servo),
  step("limits", group, "Limits", servo),
];

export function nozzleSteps(kind: MountKind): Step[] {
  const names = SERVO_NAMES[kind];
  return [
    step("prepare", "Begin", "Get ready"),
    step("marks", "Begin", "Mark the sides"),
    ...(kind === "xy"
      ? [...deflecting(names.j6, "j6"), ...deflecting(names.j7, "j7")]
      : [
          // The tilt comes first: with a straight nozzle nobody sees the rotation.
          ...deflecting(names.j7, "j7"),
          step("horn", names.j6, "Horn", "j6"),
          step("along", names.j6, "Zero", "j6"),
          step("ends", names.j6, "Ends", "j6"),
          step("turn", names.j6, "Quarter turn", "j6"),
        ]),
    step("save", "Finish", "Save"),
    step("steering", "Finish", "Steering check"),
    step("done", "Finish", "Done"),
  ];
}

const CHUTE = "Parachute servo";

/** Firmware without a memory for the angles goes on using its own, which limits around the new ones would shut out. So nothing is saved then. */
export const chuteSteps = (storable: boolean): Step[] => [
  step("prepare", CHUTE, "Get ready"),
  step("stowed", CHUTE, "Stowed"),
  step("released", CHUTE, "Released"),
  ...(storable ? [step("save", CHUTE, "Save")] : []),
  step("test", CHUTE, "Test"),
  step("done", CHUTE, "Done"),
];

/** Of the way of a servo, where the horn is put on. */
export const MIDDLE = 90;
/** Of the nozzle, deg: enough to see in which direction it tilts. */
const TILTED = 5;

/**
 * Where the servos of the nozzle have to stand when a step begins, or null when it does not matter. The one that the step is about comes
 * last; `trying` is how far somebody has got who looks for its center, or for the angle at which the horn of the rotation fits.
 */
export function placesFor({ what, servo }: Step, kind: MountKind, j6: Numbers, j7: Numbers, trying?: number): [NozzleServoName, number][] | null {
  if (what === "save") return [["j6", j6.center], ["j7", j7.center]];
  if (!servo) return null;
  const all = { j6, j7 };
  const other = servo === "j6" ? "j7" : "j6";
  const visible = kind === "polar" && servo === "j6";
  const { center, ratio, low, high } = all[other];
  return [
    [other, visible ? clamp(center + TILTED * ratio, [low, high]) : center],
    [servo, what === "horn" ? ((visible ? trying : undefined) ?? MIDDLE) : what === "straight" || what === "along" ? (trying ?? all[servo].center) : all[servo].center],
  ];
}
