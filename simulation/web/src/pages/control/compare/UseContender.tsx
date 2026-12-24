import { useMemo } from "react";
import type { RunInfo } from "../../../api/types";
import { navigate } from "../../../app/router";
import { useRun } from "../../../state/runs";
import { useVehicle } from "../../../state/vehicle";
import { Button, CheckIcon, tip, toast, useCommands } from "../../../ui";
import styles from "../control.module.css";
import { startFrom } from "../page";
import { useComparison, type CompareConfig } from "./comparison";
import { ranked } from "./ranking";
import { usePicked } from "./usePicked";

/** Puts the controller looked at into the form. */
export function UseContender({ run }: { run: RunInfo }) {
  const { detail } = useRun(run.id);
  const { data } = useComparison(run);
  const [picked] = usePicked(useMemo(() => (data ? ranked(data) : []), [data]));
  const open = useVehicle((s) => s.draft?.name);
  const config = detail?.config as unknown as CompareConfig | undefined;
  const other = config && config.vehicle.name !== open ? `The comparison was about ${config.vehicle.name}` : null;
  const reason = !picked || !config ? "There is no result yet" : other;
  const use = () => {
    const { name } = picked!.contender;
    const contender = config!.contenders.find((c) => c.name === name)!;
    const undo = startFrom({ preset: null, name, design: { controller: contender.controller, estimator: contender.estimator ?? config!.estimator } });
    navigate("control");
    toast.success(`${name} is in the form`, { action: { label: "Undo", run: undo } });
  };
  useCommands([{ id: "control.use", section: "Control", title: "Go on with the controller that is marked", icon: CheckIcon, disabled: reason !== null, run: use }]);
  return (
    <span {...tip(reason ?? "Goes on with the controller that is marked in the table")}>
      <Button variant="primary" icon={CheckIcon} disabled={reason !== null} onClick={use}>
        <span className={styles.useName}>Use {picked?.contender.name ?? "the best"}</span>
      </Button>
    </span>
  );
}
