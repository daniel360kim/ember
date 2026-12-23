import { api } from "../api/client";
import type { VehicleSpec } from "../api/specs";
import { refreshVehicles } from "../state/catalog";
import { useVehicle, vehicle } from "../state/vehicle";
import { ask, confirm } from "../ui/ConfirmDialog";
import { toast } from "../ui/Toasts";

/** Actions on vehicles as a person experiences them: with questions, notices and errors shown. */

/** Saves the draft. Resolves to whether it is on disk now. */
export async function saveVehicle(): Promise<boolean> {
  try {
    await vehicle.save();
    toast.success(`Saved ${useVehicle.getState().draft?.name ?? "vehicle"}`);
    return true;
  } catch (error) {
    toast.error("The vehicle was not saved", error, useVehicle.getState().draft);
    return false;
  }
}

/** Asks what to do with unsaved edits. Resolves to whether the current vehicle may be replaced. */
export async function leaveVehicle(): Promise<boolean> {
  const { dirty, draft } = useVehicle.getState();
  if (!dirty || !draft) return true;
  const answer = await ask(`Save changes to ${draft.name}?`, "The current vehicle has edits that are not on disk yet.", [
    { id: "discard", label: "Discard", variant: "danger" },
    { id: "save", label: "Save" },
  ]);
  return answer === "discard" || (answer === "save" && (await saveVehicle()));
}

export async function switchVehicle(id: string): Promise<void> {
  if (id !== useVehicle.getState().id && (await leaveVehicle())) await vehicle.open(id);
}

/** Stores a document under a free id and makes it the current vehicle. Missing fields take their defaults. */
export async function createVehicle(spec: object): Promise<void> {
  if (!(await leaveVehicle())) return;
  try {
    const { id } = await api.vehicles.create(spec as VehicleSpec);
    refreshVehicles();
    await vehicle.open(id);
  } catch (error) {
    toast.error("The vehicle was not created", error);
  }
}

export async function deleteVehicle(id: string, name: string): Promise<void> {
  const sure = await confirm({ title: `Delete ${name}?`, message: "The file moves to the .trash folder of the workspace. Runs made with it are kept.", action: "Delete vehicle", danger: true });
  if (!sure) return;
  try {
    await api.vehicles.remove(id);
    if (useVehicle.getState().id === id) vehicle.close();
    refreshVehicles();
  } catch (error) {
    toast.error(`${name} was not deleted`, error);
  }
}

/** A small thrust-vectored rocket to start from: 74 mm tube, F15, gimbal, parachute. */
export const STARTER_VEHICLE = {
  name: "New rocket",
  stages: [
    {
      name: "sustainer",
      body: [
        { type: "nose_cone", name: "Nose cone", shape: "ogive", length: 0.18, diameter: 0.074, material: "pla", finish: "printed_fdm" },
        { type: "body_tube", name: "Airframe", length: 0.72, diameter: 0.074, wall_thickness: 0.0015, material: "cardboard" },
      ],
      parts: [
        { type: "mass", name: "Flight computer", kind: "avionics", mass: 0.09, length: 0.08, diameter: 0.06, parent: "Airframe", placement: { anchor: "fore", offset: -0.06 } },
        { type: "mass", name: "Battery", kind: "battery", mass: 0.11, length: 0.07, diameter: 0.035, parent: "Airframe", placement: { anchor: "fore", offset: -0.16 } },
        { type: "parachute", name: "Parachute", diameter: 0.6, parent: "Airframe", placement: { anchor: "fore", offset: -0.26 } },
      ],
      motors: [{ name: "main", motor: "Estes F15", station: 0, gimbal: { pivot: 0.1, limit_deg: 5 } }],
    },
  ],
};
