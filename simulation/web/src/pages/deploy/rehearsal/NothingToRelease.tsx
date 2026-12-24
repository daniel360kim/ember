import type { VehicleSpec } from "../../../api/specs";
import { Notice } from "../../../ui";

/** Says so if the vehicle has nothing that opens at the apogee, which is what the flight computer decides about. */
export function NothingToRelease({ vehicle: { name, stages } }: { vehicle: VehicleSpec }) {
  const waits = stages.some((stage) => stage.parts.some((part) => (part.type === "parachute" || part.type === "streamer") && part.trigger.event === "apogee"));
  return !waits && <Notice tone="warn">No parachute of {name} waits for the apogee, so none is left to the flight computer. What opens here opens by itself.</Notice>;
}
