import { useMemo } from "react";
import type { MissionSpec, VehicleSpec } from "../../../api/specs";
import type { Schemas } from "../../../api/types";
import { useQueryParam } from "../../../app/router";
import { isSteered } from "../../../domain/controllers";
import { compassPoint, weatherText } from "../../../domain/weather";
import { useRun } from "../../../state/runs";
import { missionOf } from "../../fly/data";
import { useSetup as useFlySetup } from "../../fly/page";
import { defaultMission, launchText } from "../../fly/setup/mission";
import type { Board } from "../board";

/** A flight to be flown by the flight computer: which rocket, in what weather and from where, whatever steered it before. */
export interface Conditions {
  mission: MissionSpec & { vehicle: VehicleSpec };
  /** Which one of its flights; 0 is the nominal one. */
  n: number;
}

/** The same flight with the flight computer in charge, down to the ground. It holds the rocket upright, whatever the mission asks for. */
export const missionFor = ({ controller }: Pick<Board, "controller">, mission: Conditions["mission"]): MissionSpec => ({
  ...mission, controller, estimator: { type: "mahony", rate: null }, guidance: { ...mission.guidance, type: "vertical" }, simulation: { ...mission.simulation, stop: "landing" },
});

/** "2.5 m/s from W, 15 % turbulence, 1.8 m rail or rod, vertical" */
export const conditionsText = ({ mission }: Conditions): string => [weatherText(mission.environment), launchText(mission, compassPoint)].map((text) => text.replace(/^[A-Z](?=[a-z])/, (first) => first.toLowerCase())).join(", ");

/** The rocket of the board in the weather and on the guide that are set on the Fly page, or the usual ones. */
export function useUsual({ rocket }: Board, schemas: Schemas): Conditions {
  const setup = useFlySetup();
  return useMemo(() => {
    const mission = rocket.open && setup ? setup.mission : defaultMission(schemas.mission, rocket.spec, null);
    return { mission: { ...mission, name: `${rocket.spec.name}, rehearsal`, flights: 1, vehicle: rocket.spec }, n: 0 };
  }, [rocket, setup, schemas]);
}

export interface Choice {
  /** Id of the run it is taken from; empty for the usual conditions. */
  from: string;
  /** Null while the run is loaded, and when it is of no use. */
  conditions: Conditions | null;
  /** Why the chosen flight cannot be flown again. */
  problem: string | null;
  choose: (from: string, n?: number) => void;
}

/** The flight that somebody has chosen, kept in the address. */
export function useChoice(board: Board, schemas: Schemas): Choice {
  const usual = useUsual(board, schemas);
  const [from, setFrom] = useQueryParam<string>("from", "");
  const [flight, setFlight] = useQueryParam<string>("flight", "0");
  const { detail, error } = useRun(from || null);
  const mission = useMemo(() => missionOf(detail?.config), [from, detail === null]);
  const n = Math.min(Math.max(0, Math.trunc(Number(flight)) || 0), (mission?.flights ?? 1) - 1);
  const conditions = useMemo(() => (from === "" ? usual : mission && isSteered(mission.vehicle) ? { mission, n } : null), [from, usual, mission, n]);
  const problem = from === "" || conditions ? null : error ? error.message : mission ? `${mission.vehicle.name} has no gimbal, so there is nothing the flight computer could steer` : null;
  const choose = (run: string, number = 0) => {
    setFrom(run);
    setFlight(String(number));
  };
  return { from, conditions, problem, choose };
}
