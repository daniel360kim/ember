import { useMemo, useState } from "react";
import { api } from "../../../api/client";
import type { ControllerSpec } from "../../../api/types";
import { LineChart, type LineSeries } from "../../../charts";
import { sentence } from "../../../lib/format";
import { SERIES } from "../../../lib/theme";
import type { UnitMeta } from "../../../lib/units";
import { useQuery } from "../../../state/query";
import { identity, useVehicle } from "../../../state/vehicle";
import { Button, Dialog, EmptyState, ErrorIcon } from "../../../ui";
import styles from "../control.module.css";
import type { Design } from "../page";

/** What the gains of a schedule act on; docs/studio-api.md has their names. */
const GAINS: Record<string, { label: string; unit: UnitMeta }> = {
  kp: { label: "Kp, on tilt", unit: {} },
  ki: { label: "Ki, on its sum", unit: { unit: "1/s" } },
  kd: { label: "Kd, on rate", unit: { unit: "s" } },
  k_gimbal: { label: "On the deflection", unit: {} },
  k_gimbal_rate: { label: "On its rate", unit: { unit: "s" } },
  k_pending1: { label: "On the last command", unit: {} },
  k_pending2: { label: "On the one before", unit: {} },
};

/** Whether the gains change along the burn, so that the form cannot show them. */
export const hasSchedule = (controller: ControllerSpec): boolean => controller.type === "lqr" || (controller.type === "pid" && controller.schedule === "authority");

/** Opens the gains that a design works out for every moment of the burn. */
export function Schedule({ design }: { design: Design }) {
  const [open, setOpen] = useState(false);
  return (
    <div>
      <Button size="sm" onClick={() => setOpen(true)}>
        Show the gains over the burn
      </Button>
      {open && (
        <Dialog title="Gains over the burn" width={760} onClose={() => setOpen(false)} footer={<Button onClick={() => setOpen(false)}>Done</Button>}>
          <p className={styles.hint}>
            {design.controller.type === "lqr"
              ? "These are no gains for a PID. The LQR also takes back a part of the deflection and of the commands that are still under way, and only that lets it answer a tilt so strongly."
              : "The nozzle has more to say when the thrust is high, and the gains go down by as much. Above and below their average they mean the same as fixed ones."}
          </p>
          <div className={styles.schedule}>
            <Chart design={design} />
          </div>
        </Dialog>
      )}
    </div>
  );
}

function Chart({ design }: { design: Design }) {
  const vehicle = useVehicle((s) => s.draft)!;
  const { data, error } = useQuery(`gains:${identity(vehicle)}:${JSON.stringify(design)}`, () => api.control.gains({ vehicle, ...design }));
  const series = useMemo(() => {
    const drawn: Record<string, number> = {}; // Gains with the same unit share a pane. There are more gains than colours, but never in one pane.
    return Object.entries(data?.gains ?? {}).map(([name, y]): LineSeries => {
      const { label, unit } = GAINS[name] ?? { label: name, unit: {} };
      const pane = unit.unit ?? "";
      drawn[pane] = (drawn[pane] ?? -1) + 1;
      return { id: name, label, unit, y, color: SERIES[drawn[pane]] };
    });
  }, [data]);
  if (!data) return <EmptyState icon={error ? ErrorIcon : undefined} title={error ? "The gains could not be worked out" : "Working out the gains"}>{error && sentence(error.message)}</EmptyState>;
  return <LineChart title="Gains" height="fill" x={data.time} xLabel="Time (s)" series={series} />;
}
