import { Button } from "@studio/ui";
import { navigate } from "@/app/router";
import { ArmButton, notReadyFrom } from "@/domain/ArmButton";
import { isHot } from "@/domain/phases";
import { useBoard, useLive, useRefusal } from "@/live";
import styles from "./preflight.module.css";

/** The last step. It says what stands in the way, or what will be asked about. */
export function ArmPanel() {
  const refusal = useRefusal("arm");
  const checks = useLive((s) => s.checks);
  const hot = useBoard((b) => isHot(b.phase)) ?? false;
  const open = checks ? notReadyFrom(checks).length : 0;
  const ahead =
    open === 0 ? "Everything is in order. You will be asked to type ARM."
    : open === 1 ? "One thing is not in order. You will see it again before you type ARM."
    : `${open} things are not in order. You will see them again before you type ARM.`;
  return (
    <section className={styles.arm} aria-label="Arming">
      <div className={styles.armButton}>{hot ? <Button onClick={() => navigate("flight")}>Go to the Flight page</Button> : <ArmButton>Arm the rocket</ArmButton>}</div>
      <p data-refused={(refusal !== null && !hot) || undefined}>
        {hot ? "DISARM is at the top right of every page." : (refusal ?? ahead)}
      </p>
    </section>
  );
}
