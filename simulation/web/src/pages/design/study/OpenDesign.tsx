import { useState } from "react";
import type { RunInfo } from "../../../api/types";
import { navigate } from "../../../app/router";
import { createVehicle } from "../../../domain/vehicle";
import { useRun } from "../../../state/runs";
import { useVehicle } from "../../../state/vehicle";
import { Button, CheckIcon, tip, useCommands } from "../../../ui";
import { usePicked } from "./settings";
import { useStudy, vehicleOf, type StudyConfig } from "./study";

/** Saves the design on screen as a vehicle of its own and opens it. */
export function OpenDesign({ run }: { run: RunInfo }) {
  const { detail } = useRun(run.id);
  const { data: study } = useStudy(run);
  const picked = usePicked(run.id);
  const number = picked ?? study?.best ?? 0;
  const [busy, setBusy] = useState(false);
  const config = (detail?.config ?? null) as unknown as StudyConfig | null;
  const reason = !study || !config ? "There is no design yet" : number === 0 ? "This is the rocket as it is" : null;
  const open = async () => {
    const vehicle = vehicleOf(config!, study!, number);
    setBusy(true);
    await createVehicle(vehicle);
    setBusy(false);
    if (useVehicle.getState().draft?.name === vehicle.name) navigate("design");
  };
  useCommands([{ id: "design.study.open", section: "Design", title: "Open this design as a new vehicle", icon: CheckIcon, disabled: reason !== null || busy, run: () => void open() }]);
  return (
    <span {...tip(reason ?? "The vehicle that the study started from stays as it is")}>
      <Button variant="primary" icon={CheckIcon} busy={busy} disabled={reason !== null} onClick={() => void open()}>
        Open as a new vehicle
      </Button>
    </span>
  );
}
