import { useEffect } from "react";
import { Button, Panel, PlayIcon, StopIcon, tip } from "@studio/ui";
import { show } from "@/domain/format";
import { CommandButton, ResultText, run, useBoard, useCommand, useSim } from "@/live";
import { useLiveStore } from "@/live/store";
import { sideOf, tiltOf } from "./angles";
import { useServos } from "./hooks";
import styles from "./servos.module.css";

/** Below this the side to which the rocket leans is not worth naming, deg. */
const LEANING = 3;

/** The nozzle follows the lean as in flight, for somebody to see whether it does so to the right side. */
export function SteeringCheck() {
  const { mount, steering, storable, j6, j7 } = useServos();
  const lean = useBoard((b) => b.lean);
  const sim = useSim();
  const check = useCommand("steering");
  // It must not go on behind the back of whoever leaves the page.
  useEffect(() => () => void (useLiveStore.getState().state?.servos.steering && run("steering", { on: false })), []);

  const tilt = lean && tiltOf(lean);
  const leans = steering && lean && tilt! >= LEANING;
  const builtIn = storable ? null : "This firmware has the direction in its source";
  const reverse = (servo: "j6" | "j7", sign: number) => (
    <CommandButton name="save_servo" size="sm" args={{ servo, sign: -sign }} unless={builtIn}>
      Reverse {servo.toUpperCase()}
    </CommandButton>
  );
  return (
    <Panel
      title="Steering check"
      actions={
        <span {...tip(check.refusal ?? undefined)}>
          <Button size="sm" icon={steering ? StopIcon : PlayIcon} disabled={check.refusal !== null} onClick={() => void check.run({ on: !steering })}>
            {steering ? "Stop" : "Start"}
          </Button>
        </span>
      }
    >
      <div className={styles.steering} data-on={steering || undefined}>
        <p className={styles.expected}>
          {check.result?.ok === false ? (
            <ResultText result={check.result} />
          ) : leans ? (
            <>
              It leans <strong>{sideOf(lean)}</strong>, by <span className="num live">{show(tilt, "angle")}</span>. The end of the real nozzle has to point <strong>{sideOf([-lean[0], -lean[1]])}</strong>.
            </>
          ) : steering ? (
            sim ? "Lean the simulated rocket with the panel that the button in the violet band opens." : "Lean the rocket by hand, 5° to 15° to one side, then to the next."
          ) : (
            "The nozzle follows the lean of the rocket, as in flight. Right is: it moves away from the side to which the nose leans."
          )}
        </p>
        <dl>
          <dt>It goes to the same side</dt>
          <dd>
            {mount.kind === "xy" ? "The servo of that axis turns the wrong way: J6 for X, J7 for Y." : "Always: J7 turns the wrong way. Only when leaning to +Y or −Y: J6 does."}
            <span className={styles.reverse}>
              {reverse("j6", j6.sign)}
              {reverse("j7", j7.sign)}
            </span>
          </dd>
          <dt>It goes sideways</dt>
          <dd>The plugs of J6 and J7 are swapped{mount.kind === "polar" ? ", or J6 is not calibrated" : ""}.</dd>
        </dl>
      </div>
    </Panel>
  );
}
