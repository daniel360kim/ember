import { navigate } from "../../app/router";
import { createVehicle, STARTER_VEHICLE } from "../../domain/vehicle";
import { useVehicles } from "../../state/catalog";
import { useVehicle } from "../../state/vehicle";
import { Button, DesignIcon, EmptyState, FlyIcon, Page, PencilIcon, PlusIcon } from "../../ui";
import { hasPage } from "../registry";
import styles from "./overview.module.css";
import { NextSteps, RecentRuns, System } from "./SidePanels";
import { VehiclePanel } from "./VehiclePanel";

/** The current vehicle at a glance, what happened last and what to do next. */
export default function OverviewPage() {
  const draft = useVehicle((s) => s.draft);
  const error = useVehicle((s) => s.loadError);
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
        {draft ? <VehiclePanel /> : <NoVehicle error={error} />}
        <aside className={styles.aside}>
          <NextSteps />
          <RecentRuns />
          <System />
        </aside>
      </div>
    </Page>
  );
}

function NoVehicle({ error }: { error: string | null }) {
  const { data: vehicles } = useVehicles();
  const loading = useVehicle((s) => s.loading);
  if (error) {
    return (
      <EmptyState icon={DesignIcon} title="The vehicle could not be opened">
        {error}
      </EmptyState>
    );
  }
  if (!vehicles || loading || vehicles.length > 0) return <EmptyState title={vehicles && !loading ? "Choose a vehicle at the top" : "Opening the vehicle"} />;
  return (
    <EmptyState
      icon={DesignIcon}
      title="No vehicle in this workspace yet"
      actions={
        <Button icon={PlusIcon} onClick={() => void createVehicle(STARTER_VEHICLE)}>
          Start with a small thrust-vectored rocket
        </Button>
      }
    >
      Everything here is about one vehicle: its shape, its motor, and how it flies and steers.
    </EmptyState>
  );
}
