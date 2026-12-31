import type { MountKind, Servos } from "@/api/types";
import type { NozzleServoName, Numbers } from "./arithmetic";
import type { Draft, ServoDraft } from "./draft";
import type { Step } from "./plan";

/** Where somebody is in the steps, and how to get on. */
export interface Way {
  steps: Step[];
  at: Step;
  go: (id: string) => void;
  /** What stands in the way of every step now: the battery, or what a servo said when a step wanted to put it somewhere. */
  problem: string | null;
}

/** What every step of the nozzle works with. */
export interface Session extends Way {
  kind: MountKind;
  servos: Servos;
  draft: Draft;
  /** The calibration as it would be saved now. */
  numbers: Record<NozzleServoName, Numbers>;
  change: (part: Partial<Draft>) => void;
  changeServo: (servo: NozzleServoName, part: Partial<ServoDraft>) => void;
}

/** The numbers that firmware without a memory needs with every steering check. */
export const steeringArgs = ({ servos, numbers }: Session): object => {
  const of = ({ center, ratio, sign }: Numbers) => ({ center, ratio, sign });
  return { on: true, ...(!servos.storable && { j6: of(numbers.j6), j7: of(numbers.j7) }) };
};
