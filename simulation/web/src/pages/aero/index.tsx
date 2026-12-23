import { useEffect } from "react";
import { navigate, useRoute } from "../../app/router";
import { NoVehicle } from "../../domain/NoVehicle";
import { useVehicle } from "../../state/vehicle";
import { AeroIcon, Button, Page, SplitPane, useCommands } from "../../ui";
import { CoefficientsView } from "./CoefficientsView";
import { useFlowRuns } from "./data";
import { NewRun } from "./NewRun";
import { enterVehicle } from "./page";
import { RunView } from "./RunView";
import { SourcesPane } from "./SourcesPane";
import { useSources } from "./sources";

/** Aerodynamics of the current vehicle: its coefficients, and the flow solutions they are compared with. */
export default function AeroPage() {
  const { args, query } = useRoute();
  const spec = useVehicle((s) => s.draft);
  const id = useVehicle((s) => s.id);
  useEffect(() => enterVehicle(id), [id]);
  const list = useFlowRuns();
  const { sources, colors } = useSources(list.runs);
  const solve = () => navigate("aero", ["new"]);
  useCommands([{ id: "aero.new", section: "Aerodynamics", title: "Solve the flow around the vehicle", icon: AeroIcon, disabled: !spec, run: solve }]);

  const [place] = args;
  if (!spec) {
    return (
      <Page title="Aerodynamics">
        <NoVehicle>This page shows how the air pushes on a vehicle, and solves the flow around it.</NoVehicle>
      </Page>
    );
  }
  const open = place === undefined ? ({ page: "coefficients" } as const) : place === "new" ? ({ page: "new" } as const) : ({ page: "run", id: place } as const);
  return (
    <Page
      title="Aerodynamics"
      actions={
        // The form has a button of its own that starts the solver.
        open.page !== "new" && (
          <Button variant="primary" icon={AeroIcon} onClick={solve}>
            Solve the flow
          </Button>
        )
      }
    >
      <SplitPane id="aero.sources" size={Math.min(296, Math.round(innerWidth * 0.215))} min={220} max={440}>
        {[
          <SourcesPane key="sources" list={list} colors={colors} open={open} />,
          open.page === "run" ? (
            <RunView key={open.id} id={open.id} list={list} />
          ) : open.page === "new" ? (
            <NewRun key="new" from={query.from} runs={list.runs} />
          ) : (
            <CoefficientsView key="coefficients" sources={sources} />
          ),
        ]}
      </SplitPane>
    </Page>
  );
}
