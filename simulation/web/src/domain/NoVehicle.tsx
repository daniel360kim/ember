import type { ReactNode } from "react";
import { useVehicles } from "../state/catalog";
import { useVehicle } from "../state/vehicle";
import { Button, DesignIcon, EmptyState, PlusIcon } from "../ui";
import { createVehicle, STARTER_VEHICLE } from "./vehicle";

interface NoVehicleProps {
  /** Other ways to get one that the page offers. */
  actions?: ReactNode;
  /** What the page is about, for somebody who has none yet. */
  children: ReactNode;
}

/** What a page shows while no vehicle is open. */
export function NoVehicle({ actions, children }: NoVehicleProps) {
  const { data: vehicles } = useVehicles();
  const loading = useVehicle((s) => s.loading);
  const error = useVehicle((s) => s.loadError);
  if (error) {
    return (
      <EmptyState icon={DesignIcon} title="The vehicle could not be opened" actions={actions}>
        {error}
      </EmptyState>
    );
  }
  if (!vehicles || loading) return <EmptyState title="Opening the vehicle" />;
  if (vehicles.length > 0) return <EmptyState title="Choose a vehicle at the top" actions={actions} />;
  return (
    <EmptyState
      icon={DesignIcon}
      title="No vehicle in this workspace yet"
      actions={
        <>
          <Button icon={PlusIcon} onClick={() => void createVehicle(STARTER_VEHICLE)}>
            Start with a small thrust-vectored rocket
          </Button>
          {actions}
        </>
      }
    >
      {children}
    </EmptyState>
  );
}
