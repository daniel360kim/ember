import { useMemo } from "react";
import { api } from "../../api/client";
import type { DeployTarget, FirmwareCheck, FirmwareStatus, LoopAnalysis, PolicyExport, Schemas } from "../../api/types";
import { usePolicy, type Policy } from "../../domain/training";
import { Flight } from "../../state/flights";
import { invalidate, useLasting, useQuery, type Query } from "../../state/query";
import type { Flown } from "../fly/replay/facts";
import type { Board, Candidate } from "./board";
import { usePage } from "./page";
import { missionFor, useChoice, type Choice, type Conditions } from "./rehearsal/conditions";

/** Server data of this page. */

export const useFirmware = (): Query<FirmwareStatus> => useQuery("firmware", api.deploy.firmware);

/** What goes into a policy and comes out of it. */
export const useNetwork = (policy: Candidate | null): Query<Policy> => usePolicy(policy?.run.id ?? "", policy?.checkpoint ?? "best.pt", policy?.saved.iteration ?? null);

/** Whether the flight computer can run it, and why not. Null while nobody knows. A policy that cannot be read is left to those who need it, who say why. */
export function useFitness(policy: Candidate | null): { runs: boolean; obstacle: string | null } | null {
  const { data, error } = useNetwork(policy);
  if (!policy || error) return { runs: true, obstacle: null };
  return data && { runs: data.header.obstacle === null, obstacle: data.header.obstacle };
}

/** A policy written for another computer. While it is written again with another class name, the files before stay. */
export function useExported(policy: Candidate | null, target: DeployTarget, className: string): Query<PolicyExport> & { stale: boolean; reload: () => void } {
  const source = policy && `${policy.run.id}/${policy.checkpoint}?${policy.saved.iteration}`; // whichever rocket it goes into
  const wanted = useFitness(policy)?.runs || target !== "cpp";
  const query = useQuery(source && wanted ? `export:${source}:${target}:${target === "cpp" ? className : ""}` : null, () =>
    api.deploy.export({ run: policy!.run.id, checkpoint: policy!.checkpoint, target, class_name: className }),
  );
  return { ...useLasting(query, `${source}:${target}`), stale: query.data === null };
}

/** What the flight computer does about the launch and about a lean. */
export const useFirmwareCheck = (board: Board): Query<FirmwareCheck> =>
  useQuery(useFitness(board.policy)?.runs ? `deploy-check:${board.key}` : null, () => api.deploy.check({ vehicle: board.rocket.spec, controller: board.controller }));

/** How stable the loop is with this on board. */
export const useMargins = (board: Board): Query<LoopAnalysis> =>
  useQuery(useFitness(board.policy)?.runs ? `deploy-loop:${board.key}` : null, () => api.control.analyze({ vehicle: board.rocket.spec, controller: board.controller, estimator: { type: "mahony", rate: null } }));

// --- a rehearsal ---------------------------------------------------------------------------------------

export interface Rehearsal {
  /** What flew, and where: the settings may have changed since. */
  conditions: Conditions;
  flown: Flown;
}

export interface RehearsalQuery extends Query<Rehearsal> {
  /** It is about an earlier flight than the one that is chosen now. */
  stale: boolean;
  start: () => void;
}

/** A flight with the flight computer in charge. It takes some seconds, so somebody has to ask for it. */
export function useRehearsal(board: Board, conditions: Conditions | null): RehearsalQuery {
  const mission = useMemo(() => conditions && missionFor(board, conditions.mission), [board, conditions]);
  const key = useMemo(() => mission && `rehearsal:${board.key}:${conditions!.n}:${JSON.stringify(mission)}`, [mission, conditions]);
  const asked = usePage((s) => key !== null && s.asked.includes(key));
  const { reload, ...query } = useQuery(asked ? key : null, async (): Promise<Rehearsal> => {
    const answer = await api.deploy.rehearse({ mission: mission!, flight: conditions!.n });
    return { conditions: conditions!, flown: { flight: new Flight(answer), vehicle: conditions!.mission.vehicle, mission: mission! } };
  });
  const start = () => {
    if (asked) {
      // It has failed, or somebody has changed the firmware. Then the checks of it are out of date as well.
      invalidate("deploy-");
      reload();
    } else if (key) usePage.setState((s) => ({ asked: [...s.asked, key] }));
  };
  return { ...useLasting(query, board.origin), stale: query.data === null, start };
}

/** The flight that is chosen, what came of it, and why it cannot be flown. */
export function useChosen(board: Board, schemas: Schemas): { choice: Choice; rehearsal: RehearsalQuery; obstacle: string | null } {
  const choice = useChoice(board, schemas);
  const rehearsal = useRehearsal(board, choice.conditions);
  const { data: firmware } = useFirmware();
  return { choice, rehearsal, obstacle: firmware?.problem ?? choice.problem };
}
