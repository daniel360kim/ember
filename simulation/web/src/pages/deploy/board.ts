import { useMemo } from "react";
import type { FirmwareSpec, VehicleSpec } from "../../api/specs";
import type { RunInfo, Schemas } from "../../api/types";
import { isSteered } from "../../domain/controllers";
import { policyName, sourceIn, type Checkpoint, type SavedPolicy, type Training } from "../../domain/training";
import { emptyValue, modelShape } from "../../form/schema";
import { useMeta } from "../../state/catalog";
import { identity, useVehicle } from "../../state/vehicle";
import { useSetup as useFlySetup } from "../fly/page";

/** What this page is about: a flight computer with something on board that steers, in its rocket. */
export interface Board {
  /** Where it comes from: the PID, or a checkpoint of a training. Stays the same while a training goes on or somebody changes the gains. */
  origin: string;
  /** Stands for what steers right now, for ever: a training under way that finds a better policy gives it another one. */
  id: string;
  /** Changes with the rocket as well, and only means something until the page is loaded again. */
  key: string;
  /** What steers. */
  name: string;
  controller: FirmwareSpec;
  /** Null for the PID that is part of the firmware. */
  policy: Candidate | null;
  rocket: Rocket;
}

/** A policy on its way to the flight computer. */
export interface Candidate {
  run: RunInfo;
  training: Training;
  checkpoint: Checkpoint;
  saved: SavedPolicy;
}

export interface Rocket {
  spec: VehicleSpec;
  /** The vehicle that is open in the application, with everything that was changed about it. */
  open: boolean;
}

/** The open vehicle if it is the one that was trained on, as it is by now, else that one as it was then. Null without a rocket that can be steered. */
export function useRocket(trained: VehicleSpec | null): Rocket | null {
  const draft = useVehicle((s) => s.draft);
  const invalid = useVehicle((s) => s.errors.length > 0);
  const usable = draft !== null && !invalid && isSteered(draft) && (trained === null || trained.name === draft.name);
  return useMemo(() => (usable ? { spec: draft, open: true } : trained && { spec: trained, open: false }), [usable, draft, trained]);
}

const firmwareWith = (schemas: Schemas, settings: Partial<FirmwareSpec>): FirmwareSpec => ({ ...(emptyValue(modelShape(schemas.mission, "FirmwareSpec")) as FirmwareSpec), ...settings });

/** The PID of the firmware in the open vehicle, with the gains that somebody has set for its flights. */
export function usePidBoard(schemas: Schemas): Board | null {
  const rocket = useRocket(null);
  const flown = useFlySetup()?.mission.controller;
  return useMemo(() => {
    if (!rocket) return null;
    const gains = flown && "kp" in flown ? { kp: flown.kp, ki: flown.ki, kd: flown.kd } : {};
    const controller = firmwareWith(schemas, gains);
    const origin = `pid in ${rocket.spec.name}`;
    const id = `${origin} ${controller.kp} ${controller.ki} ${controller.kd}`;
    return { origin, id, key: `${id}:${identity(rocket.spec)}`, name: "PID of the firmware", controller, policy: null, rocket };
  }, [schemas, rocket, flown]);
}

/** A policy of a training. Null while something about it is not known yet. */
export function usePolicyBoard(schemas: Schemas, run: RunInfo, training: Training | null, checkpoint: Checkpoint, saved: SavedPolicy | null): Board | null {
  const rocket = useRocket(training?.vehicle ?? null);
  const { data: meta } = useMeta();
  return useMemo(() => {
    if (!rocket || !meta || !training || !saved) return null;
    const controller = firmwareWith(schemas, { policy: sourceIn(meta.runs, run.id, checkpoint) });
    const origin = `${run.id}/${checkpoint}`;
    const id = `${origin}?${saved.iteration}`;
    return { origin, id, key: `${id}:${identity(rocket.spec)}`, name: policyName(run, checkpoint), controller, policy: { run, training, checkpoint, saved }, rocket };
  }, [schemas, rocket, meta, run, training, checkpoint, saved?.iteration]);
}
