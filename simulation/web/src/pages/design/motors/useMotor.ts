import type { MotorMount } from "../../../api/specs";
import type { MotorCurve } from "../../../api/types";
import { api } from "../../../api/client";
import { useQuery, type Query } from "../../../state/query";

type MotorRef = MotorMount["motor"];

/** The motor behind whatever a mount holds, with its curves. */
export function useMotor(ref: MotorRef | null): Query<MotorCurve> {
  return useQuery(ref === null ? null : `motor:${JSON.stringify(ref)}`, () => api.motors.resolve(ref!));
}
