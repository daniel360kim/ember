import { useMemo } from "react";
import type { Schemas } from "../../../api/types";
import { changesBetween } from "../../../domain/changes";
import type { Query } from "../../../state/query";
import { useBatchSummary } from "../batch/flown";
import type { Board } from "../board";
import { useChosen, useExported, useFirmwareCheck, useMargins, useNetwork } from "../data";
import { usePage } from "../page";
import type { Evidence, Found } from "./checks";

const found = <T>({ data, error }: Query<T>): Found<T> => data ?? error;

/** Everything that is known about a board. What is not a matter of seconds has to be asked for. */
export function useEvidence(board: Board, schemas: Schemas): Evidence {
  const { policy, rocket } = board;
  const network = useNetwork(policy);
  const exported = useExported(policy, "cpp", usePage((s) => s.className));
  const { rehearsal } = useChosen(board, schemas);
  const { summary, flying } = useBatchSummary(board);
  const trained = policy?.training.vehicle;
  const changes = useMemo(() => (trained ? changesBetween(schemas.mission, { vehicle: trained }, { vehicle: rocket.spec }) : []), [schemas, trained, rocket]);
  return {
    board, changes, network: network.data?.header ?? network.error, report: exported.data?.report ?? exported.error, firmware: found(useFirmwareCheck(board)), loop: found(useMargins(board)),
    rehearsal: rehearsal.stale ? null : found(rehearsal), batch: summary, flying: { one: rehearsal.loading, many: flying },
  };
}
