import { useState } from "react";
import { ApiError, api } from "../../../api/client";
import type { VehicleSpec } from "../../../api/specs";
import type { JsonSchema } from "../../../api/types";
import { navigate } from "../../../app/router";
import { useVehicle } from "../../../state/vehicle";
import { Button, DesignIcon, tip, toast, useCommands } from "../../../ui";
import { configOf, problemOf, useStudies, useStudySetup } from "./settings";

/** The button that starts a study, and goes to where it can be watched. */
export function StartStudy({ spec, schema }: { spec: VehicleSpec; schema: JsonSchema }) {
  const setup = useStudySetup(spec, schema);
  const invalid = useVehicle((s) => s.errors.length > 0);
  const [busy, setBusy] = useState(false);
  const reason = invalid ? "The design is not valid" : setup ? problemOf(spec, setup) : "Loading";
  const start = async () => {
    const config = { ...configOf(setup!), vehicle: spec };
    setBusy(true);
    try {
      const { id } = await api.runs.create("optimize", config);
      useStudies.setState({ refused: [], picked: null });
      navigate("design", [id]);
    } catch (error) {
      useStudies.setState({ refused: error instanceof ApiError ? error.errors : [] });
      toast.error("The study could not be started", error, config);
    }
    setBusy(false);
  };
  useCommands([{ id: "design.study.start", section: "Design", title: "Start the design study", icon: DesignIcon, keys: "mod+enter", disabled: reason !== null || busy, run: () => void start() }]);
  return (
    <span {...tip(reason ?? "Build, fly and compare designs", { keys: reason ? undefined : "mod+enter" })}>
      <Button variant="primary" icon={DesignIcon} busy={busy} disabled={reason !== null} onClick={() => void start()}>
        Start the study
      </Button>
    </span>
  );
}
