import { useEffect, useMemo } from "react";
import { ApiError, api } from "../../../api/client";
import type { MissionSpec, VehicleSpec } from "../../../api/specs";
import { correctionsIn } from "../../../domain/parameters";
import { usePaced } from "../../../lib/dom";
import { sentence } from "../../../lib/format";
import { placeName } from "../../../lib/path";
import { Flight } from "../../../state/flights";
import { invalidate, useInStep } from "../../../state/query";
import { useVehicle } from "../../../state/vehicle";
import { forVehicle, type Mission } from "./mission";

/** ms between flights while settings keep changing, so that a number can be typed without one for every digit. */
const PACE = 100;
/** ms after which a flight is given up when its settings are no longer the present ones. A shorter one is shown on the way. */
const PATIENCE = 250;

/** What a flight with the settings on screen would be. */
export interface Preview {
  /** The last one that was flown for this vehicle; null before the first and while there is a problem. */
  flight: Flight | null;
  /** The settings have changed since, and their flight is on its way. */
  stale: boolean;
  /** Why there is none with the present settings, in a sentence. */
  problem: string | null;
}

/** Everything that decides the nominal flight. Another name or number of flights makes no difference to it, nor does what only varies between them. */
export const nominalMission = (mission: Mission, vehicle: VehicleSpec): MissionSpec => ({ ...forVehicle(mission, vehicle), vehicle, name: "", flights: 1, dispersions: correctionsIn(mission.dispersions) });

/** Why the server refuses, with the place of the first mistake if it names one. */
function reasonOf(error: Error, mission: MissionSpec): string {
  const [first] = error instanceof ApiError ? error.errors : [];
  return sentence(first?.path ? `${placeName(mission, first.path)}: ${first.message}` : error.message);
}

/** Flies as soon as the settings change. `ready`: they are complete and without mistakes. */
export function usePreview(mission: Mission, vehicle: VehicleSpec, ready: boolean): Preview {
  const id = useVehicle((s) => s.id);
  const { type } = forVehicle(mission, vehicle).controller;
  // It flies hundreds of short flights in its head for every step of a real one.
  const slow = type === "mppi";
  const wanted = useMemo(() => (ready && !slow ? { id, mission: nominalMission(mission, vehicle) } : null), [id, mission, vehicle, ready, slow]);
  useEffect(() => {
    // What a vehicle refers to, a policy and the firmware are files. The server looks at them with every request, so it has to be asked again.
    const lookAgain = () => invalidate("preview:");
    lookAgain(); // before the first request below
    addEventListener("focus", lookAgain);
    return () => removeEventListener("focus", lookAgain);
  }, []);
  const flown = usePaced(wanted, PACE);
  const key = useMemo(() => flown && `preview:${JSON.stringify(flown.mission)}`, [flown]);
  const { data, error, stale } = useInStep(key, async (signal) => new Flight(await api.preview(flown!.mission, signal)), flown?.id ?? "", PATIENCE);
  const problem = slow ? "MPPI takes too long to be flown with every change." : error && flown && reasonOf(error, flown.mission);
  return { flight: flown?.id === id && !problem ? data : null, stale: stale || flown !== wanted, problem };
}
