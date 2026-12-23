import { navigate } from "../../app/router";
import { NoVehicle } from "../../domain/NoVehicle";
import { useVehicle } from "../../state/vehicle";
import { Button, FlyIcon, Page, PencilIcon } from "../../ui";
import { hasPage } from "../registry";
import styles from "./overview.module.css";
import { NextSteps, RecentRuns, System } from "./SidePanels";
import { VehiclePanel } from "./VehiclePanel";

/** The current vehicle at a glance, what happened last and what to do next. */
export default function OverviewPage() {
  const draft = useVehicle((s) => s.draft);
  return (
    <Page
      title={draft?.name ?? "Overview"}
      detail={draft?.description}
      actions={
        draft && (
          <>
            {hasPage("design") && (
              <Button icon={PencilIcon} onClick={() => navigate("design")}>
                Edit design
              </Button>
            )}
            {hasPage("fly") && (
              <Button variant="primary" icon={FlyIcon} onClick={() => navigate("fly")}>
                Fly
              </Button>
            )}
          </>
        )
      }
    >
      <div className={`panes ${styles.overview}`}>
        {draft ? <VehiclePanel /> : <NoVehicle>Everything here is about one vehicle: its shape, its motor, and how it flies and steers.</NoVehicle>}
        <aside className={styles.aside}>
          <NextSteps />
          <RecentRuns />
          <System />
        </aside>
      </div>
    </Page>
  );
}
