import { useMemo } from "react";
import { api } from "../api/client";
import type { EstimatorSpec, GuidanceSpec, VehicleSpec } from "../api/specs";
import type { ControllerSpec, ControllerSummary } from "../api/types";
import { formatNumber } from "../lib/format";
import { useQuery } from "../state/query";
import { useVehicle } from "../state/vehicle";
import type { SelectOption } from "../ui/Select";

/** What the application knows about controllers, for every page that chooses, flies or compares them. */

export type ControllerType = ControllerSpec["type"];

export const CONTROLLERS: Record<ControllerType, { name: string; model: string }> = {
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

/** Whether one servo turns the whole mount and the other tilts the motor in it, instead of one for x and one for y. */
export const isPolar = (vehicle: VehicleSpec): boolean => vehicle.stages.some((stage) => stage.motors.some((mount) => mount.gimbal?.mount?.type === "polar"));

/** "PID 0.8 0.1 0.15": a controller with its gains, if it has some that people know by heart. */
export function controllerText(controller: ControllerSpec): string {
  const { name } = CONTROLLERS[controller.type];
  if (controller.type === "firmware" && controller.policy) return `${name} with a policy`;
  return "kp" in controller ? `${name} ${[controller.kp, controller.ki, controller.kd].map((gain) => formatNumber(gain, 3)).join(" ")}` : name;
}

// --- saved ones -----------------------------------------------------------------------------------------

/** Where the Control page saves controllers. Also the key under which their list is cached. */
export const CONTROLLER_FOLDER = "configs/controllers";

/** A controller with the filter that tells it the attitude. */
export interface SavedDesign {
  id: string;
  name: string;
  controller: ControllerSpec;
  estimator: EstimatorSpec;
}

type Usable = ControllerSummary & { controller: ControllerSpec };

const isUsable = (file: ControllerSummary): file is Usable => file.controller !== null && !file.error;

const savedDesign = ({ id, name, controller, estimator }: Usable): SavedDesign => ({ id, name, controller, estimator: estimator ?? { type: "mahony", rate: null } });

/** Controllers that were saved for the open vehicle, or for none in particular. */
export function useSavedDesigns(): SavedDesign[] {
  const { data } = useQuery(CONTROLLER_FOLDER, api.controllers.list);
  const id = useVehicle((s) => s.id);
  return useMemo(() => (data ?? []).filter(isUsable).filter((file) => file.vehicle === null || file.vehicle === id).map(savedDesign), [data, id]);
}

// --- forms --------------------------------------------------------------------------------------------

/** Settings people change first, by type. */
export const MAIN_SETTINGS: Partial<Record<ControllerType, string[]>> = {
  pid: ["kp", "ki", "kd"], firmware: ["kp", "ki", "kd"], lqr: ["tilt_max_deg", "rate_max_deg_s", "gimbal_max_deg"], indi: ["attitude_bandwidth", "rate_bandwidth"], mpc: ["horizon", "tilt_max_deg", "gimbal_max_deg"],
  mppi: ["samples", "horizon"], policy: ["checkpoint"],
};

/** Settings of the guidance for the way back to the pad, and those that each kind of guidance has no use for. */
export const RETURN_SETTINGS = ["position_gain", "velocity_gain", "max_lean_deg"];
export const UNUSED_GUIDANCE: Record<GuidanceSpec["type"], string[]> = {
  vertical: ["profile", ...RETURN_SETTINGS], launch_attitude: ["profile", ...RETURN_SETTINGS], attitude_profile: RETURN_SETTINGS, return_to_pad: ["profile"],
};

export const CONTROL_LABELS = {
  "PidSpec.kp": "Kp, on tilt", "PidSpec.ki": "Ki, on its sum", "PidSpec.kd": "Kd, on rate", "FirmwareSpec.kp": "Kp, on tilt", "FirmwareSpec.ki": "Ki, on its sum", "FirmwareSpec.kd": "Kd, on rate",
  "FirmwareSpec.policy": "Policy on board", "FirmwareSpec.opens_parachute": "Opens the parachute",
  "PolicySpec.checkpoint": "Training", "EstimatorSpec.type": "Attitude from", "EstimatorSpec.rate": "Filter rate", "GuidanceSpec.type": "Hold", "GuidanceSpec.profile": "Attitudes", tilt_max_deg: "Tilt allowed",
  rate_max_deg_s: "Rate allowed", gimbal_max_deg: "Deflection allowed",
};

export const CONTROL_CHOICES = {
  "EstimatorSpec.type": [
    { value: "truth", label: "Perfect knowledge" }, { value: "noisy", label: "Perfect, with noisy rates" }, { value: "mahony", label: "Mahony filter", hint: "firmware" }, { value: "ekf", label: "Kalman filter" },
  ],
  "GuidanceSpec.type": [
    { value: "vertical", label: "Vertical" }, { value: "launch_attitude", label: "Attitude at launch" }, { value: "attitude_profile", label: "A schedule" }, { value: "return_to_pad", label: "Over the pad" },
  ],
} satisfies Record<string, SelectOption<string>[]>;
