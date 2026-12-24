import { useState } from "react";
import { api } from "../../../api/client";
import { CONTROLLER_FOLDER, type SavedDesign } from "../../../domain/controllers";
import { otherColors, useOverlay } from "../../../domain/overlay";
import { equal } from "../../../lib/equal";
import { invalidate } from "../../../state/query";
import { useRunsStore } from "../../../state/runs";
import { useVehicle } from "../../../state/vehicle";
import { Button, Checkbox, PlusIcon, tip, toast } from "../../../ui";
import styles from "../control.module.css";
import { canSteer } from "../data";
import type { Design } from "../page";
import { designText, kindName } from "./kinds";

interface OverlaysProps {
  saved: readonly SavedDesign[];
  /** The present one. */
  design: Design;
  /** File it came from. */
  current: string | null;
  changed: boolean;
}

/** Saved controllers of this vehicle, to lay over the present one in every chart. */
export function Overlays({ saved, design, current, changed }: OverlaysProps) {
  const { slots, lay } = useOverlay();
  const colors = otherColors(slots);
  const [busy, setBusy] = useState(false);
  /** Saves the present gains under a name of their own, so that they can be compared with what comes next. */
  const keep = async () => {
    const same = saved.find((s) => equal(s.controller, design.controller) && equal(s.estimator, design.estimator));
    if (same) return lay(same.id, true);
    const vehicle = useVehicle.getState().id;
    const { controller } = design;
    const training = controller.type === "policy" ? useRunsStore.getState().runs.find((r) => r.id === controller.checkpoint) : undefined;
    const name = nameFor(training?.name ?? designText(controller), saved.map((s) => s.name));
    setBusy(true);
    try {
      const { id } = await api.controllers.create({ name, vehicle, ...design });
      invalidate(CONTROLLER_FOLDER);
      lay(id, true);
    } catch (error) {
      toast.error("The gains were not kept", error, design);
    }
    setBusy(false);
  };
  return (
    <div className={styles.overlays}>
      {saved.length > 0 ? (
        <ul>
          {saved.map((s) => {
            const color = colors.get(s.id);
            return (
              <li key={s.id}>
                <Checkbox hideLabel label={`Compare with ${s.name}`} checked={color !== undefined} onChange={(on) => lay(s.id, on)} />
                <span className={styles.dot} style={{ background: color }} />
                <span className="truncate" {...tip(s.name)}>{s.name}</span>
                <span className={styles.overlayKind}>{s.id === current ? (changed ? "before the changes" : "the present one") : kindName(s.controller)}</span>
              </li>
            );
          })}
        </ul>
      ) : (
        <p className={styles.hint}>Keep the present controller, then change it: both stay in the charts.</p>
      )}
      <Button size="sm" icon={PlusIcon} busy={busy} disabled={!canSteer(design)} onClick={() => void keep()}>
        Keep this controller
      </Button>
    </div>
  );
}

/** With a number if there is one already. */
function nameFor(text: string, taken: readonly string[]): string {
  let name = text;
  for (let n = 2; taken.includes(name); n++) name = `${text} (${n})`;
  return name;
}
