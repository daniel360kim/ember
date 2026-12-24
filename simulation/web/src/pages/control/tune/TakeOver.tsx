import type { RunInfo } from "../../../api/types";
import { navigate } from "../../../app/router";
import { useRun } from "../../../state/runs";
import { useVehicle } from "../../../state/vehicle";
import { Button, CheckIcon, tip, toast, useCommands } from "../../../ui";
import { startFrom } from "../page";
import { tuneSummary, type TuneConfig } from "./tuning";

/** Puts the result of a search into the form. */
export function TakeOver({ run }: { run: RunInfo }) {
  const { detail } = useRun(run.id);
  const open = useVehicle((s) => s.draft?.name);
  const config = detail?.config as unknown as TuneConfig | undefined;
  const summary = tuneSummary(run.summary);
  const other = config && config.vehicle.name !== open ? `The search was about ${config.vehicle.name}` : null;
  const reason = !summary || !config ? "There is no result yet" : other;
  const take = () => {
    const undo = startFrom({ preset: null, name: run.name, design: { controller: summary!.controller, estimator: config!.estimator } });
    navigate("control");
    toast.success("The new gains are in the form", { action: { label: "Undo", run: undo } });
  };
  useCommands([{ id: "control.take", section: "Control", title: "Take over the gains that were found", icon: CheckIcon, disabled: reason !== null, run: take }]);
  return (
    <span {...tip(reason ?? undefined)}>
      <Button variant="primary" icon={CheckIcon} disabled={reason !== null} onClick={take}>
        Take over these gains
      </Button>
    </span>
  );
}
