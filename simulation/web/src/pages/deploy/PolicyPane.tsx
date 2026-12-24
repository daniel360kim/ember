import { useMemo } from "react";
import { api } from "../../api/client";
import type { RunInfo } from "../../api/types";
import { href } from "../../app/router";
import { RunList } from "../../domain/RunList";
import { costText, resultOf, successText } from "../../domain/training";
import { useQuery } from "../../state/query";
import { useRuns } from "../../state/runs";
import { useVehicle } from "../../state/vehicle";
import { Badge } from "../../ui";
import styles from "./deploy.module.css";

/** What can steer on the flight computer: the PID that the firmware has, or a trained policy. `run`: the training on screen, null for the PID. */
export function PolicyPane({ run }: { run: string | null }) {
  const runs = useRuns("train");
  const open = useVehicle((s) => s.draft?.name);
  const { data } = useQuery(runs.length > 0 ? `algorithms:${runs.map((r) => r.id).join()}` : null, api.trainings.algorithms);
  const facts = useMemo(() => new Map(Object.values(data ?? {}).flat().map((fact) => [fact.id, fact])), [data]);
  /** What sets a training apart from those that are for the rocket and the flight at hand. */
  const badge = ({ id }: RunInfo) => {
    const fact = facts.get(id);
    if (fact?.task === "landing") return <Badge>lands</Badge>;
    return fact && open && fact.vehicle !== open && <Badge>{fact.vehicle}</Badge>;
  };
  return (
    <div className={styles.pane}>
      <a href={href("deploy")} className={styles.builtIn} aria-current={run === null ? "page" : undefined}>
        PID of the firmware
        <span>Is on the flight computer already</span>
      </a>
      <h3 className={`section ${styles.paneTitle}`}>Trained policies</h3>
      <RunList
        kind="train" noun="training" page="deploy" selected={run} main={null} result={resultText} badge={badge} live
        empty="None yet. The Train page teaches a policy to steer in some minutes, and from here it goes to the flight computer."
      />
    </div>
  );
}

function resultText(info: RunInfo) {
  const result = resultOf(info);
  const { best, reference } = result;
  if (!best) return "No policy";
  return [successText(result), ...(reference ? [costText(best.cost, reference.pid.cost)] : [])].join(", ");
}
