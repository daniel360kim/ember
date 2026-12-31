import { useState } from "react";
import { Button, Dialog } from "@studio/ui";
import type { Checks } from "@/api/types";
import { navigate } from "@/app/router";
import { ArmButton, notReadyFrom } from "@/domain/ArmButton";
import { Problems } from "@/domain/ConfirmWord";
import { isOverridden, setOverride } from "@/domain/overrides";
import { isHot } from "@/domain/phases";
import { useBoard, useLive, useRefusal } from "@/live";
import styles from "./preflight.module.css";

/** The last step. It says what stands in the way, or what will be asked about. */
export function ArmPanel() {
  const refusal = useRefusal("arm");
  const checks = useLive((s) => s.checks);
  const hot = useBoard((b) => isHot(b.phase)) ?? false;
  const [asking, setAsking] = useState(false);
  const open = checks ? notReadyFrom(checks).length : 0;
  const overridden = checks?.overridden ?? 0;
  const ahead =
    open === 0 ? `${overridden > 0 ? `Everything is in order or overridden (${overridden}).` : "Everything is in order."} You will be asked to type ARM.`
    : open === 1 ? "One thing is not in order. You will see it again before you type ARM."
    : `${open} things are not in order. You will see them again before you type ARM.`;
  return (
    <section className={styles.arm} aria-label="Arming">
      <div className={styles.armButton}>{hot ? <Button onClick={() => navigate("flight")}>Go to the Flight page</Button> : <ArmButton>Arm the rocket</ArmButton>}</div>
      <p data-refused={(refusal !== null && !hot) || undefined}>
        {hot ? "DISARM is at the top right of every page." : (refusal ?? ahead)}
      </p>
      {!hot && checks && (
        <div className={styles.all}>
          <Button size="sm" disabled={open === 0} onClick={() => setAsking(true)}>
            Override the rest
          </Button>
          <Button
            size="sm" variant="quiet" disabled={overridden === 0}
            onClick={() => void setOverride([...checks.auto.filter(isOverridden).map((c) => c.id), ...checks.manual.filter((m) => m.overridden).map((m) => m.id)], false)}
          >
            Remove all overrides
          </Button>
        </div>
      )}
      {asking && checks && <OverrideRest checks={checks} onClose={() => setAsking(false)} />}
    </section>
  );
}

/** Everything at once, but not without having seen it. */
function OverrideRest({ checks, onClose }: { checks: Checks; onClose: () => void }) {
  const open = notReadyFrom(checks);
  const can = (id: string) => checks.manual.some((m) => m.id === id) || checks.auto.some((c) => c.id === id && c.override?.refused === null);
  const those = open.filter(({ id }) => can(id));
  const others = open.filter(({ id }) => !can(id));
  return (
    <Dialog
      title="Override everything that is not in order?" width={520} onClose={onClose}
      footer={
        <>
          <Button variant="quiet" onClick={onClose}>
            Cancel
          </Button>
          <Button variant="danger" disabled={those.length === 0} onClick={() => void setOverride(those.map((c) => c.id), true).then(onClose)}>
            {those.length === 1 ? "Override it" : `Override all ${those.length}`}
          </Button>
        </>
      }
    >
      <div className={styles.rest}>
        <p>These no longer count as not ready. They stay in sight here and on the Flight page until you remove the override or connect again.</p>
        <Problems title={`${those.length} to override`} of={those} />
        {others.length > 0 && <Problems title="Cannot be overridden, or still being checked" of={others} />}
      </div>
    </Dialog>
  );
}
