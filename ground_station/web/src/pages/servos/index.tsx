import { lazy, type KeyboardEvent } from "react";
import { cx } from "@studio/lib/dom";
import { Button, EmptyState, GimbalIcon, KeyHint, Notice, Page, Panel, StatusDot, useCommands } from "@studio/ui";
import type { ServoName } from "@/api/types";
import { NothingConnected, useConnected } from "@/app/NothingConnected";
import { navigate, useRoute } from "@/app/router";
import { CommandButton, run, useLive, useRefusal } from "@/live";
import { ChuteCard } from "./ChuteCard";
import { MountPanel } from "./MountPanel";
import { NozzlePanel } from "./NozzlePanel";
import { NozzleServoCard } from "./NozzleServoCard";
import { focusServo } from "./ServoCard";
import { SteeringCheck } from "./SteeringCheck";
import styles from "./servos.module.css";

/** Downloaded when somebody calibrates. */
const Calibrate = lazy(async () => ({ default: (await import("./calibrate")).Calibrate }));

export default function ServosPage() {
  const [task, what] = useRoute().args;
  if (task === "calibrate" && (what === "nozzle" || what === "chute")) return <Calibrate key={what} what={what} onClose={() => navigate("servos")} />;
  return <ManualControl />;
}

const ORDER: { servo: ServoName; title: string }[] = [
  { servo: "j6", title: "Move servo J6" }, { servo: "j7", title: "Move servo J7" }, { servo: "chute", title: "Move the parachute servo" },
];

/** Moving servos by hand, and everything that is set about them. */
function ManualControl() {
  const connected = useConnected();
  const known = useLive((s) => s.servos.known);
  const storable = useLive((s) => s.servos.storable);
  const kind = useLive((s) => s.servos.mount.kind);
  const cannotRead = useRefusal("read_servos");
  const ready = connected && known !== null && known !== "unknown";
  useCommands([
    { id: "servos.center", section: "Servos", title: "Center the nozzle", icon: GimbalIcon, disabled: !ready, run: () => void run("center") },
    ...ORDER.map(({ servo, title }, i) => ({ id: `servos.${servo}`, section: "Servos", title, keywords: "angle test", keys: String(i + 1), disabled: !ready, run: () => focusServo(servo) })),
  ]);
  if (!connected) return <NothingConnected />;
  if (!ready) {
    return (
      <Page title="Servos">
        <EmptyState title={cannotRead ? "Nothing to set here now" : "Reading the servo settings from the board"} actions={!cannotRead && <CommandButton name="read_servos">Read again</CommandButton>}>
          {cannotRead}
        </EmptyState>
      </Page>
    );
  }

  const onKeyDown = (event: KeyboardEvent<HTMLElement>) => {
    const by = { PageDown: 1, PageUp: -1 }[event.key];
    const target = event.target as Element;
    const card = target.closest<HTMLElement>("[data-servo]");
    if (!by || !card || target.closest("dialog")) return;
    event.preventDefault();
    const at = ORDER.findIndex(({ servo }) => servo === card.dataset.servo);
    focusServo(ORDER[(at + by + ORDER.length) % ORDER.length]!.servo);
  };
  return (
    <Page
      title="Servos" detail={<Situation />}
      actions={
        <>
          <Button onClick={() => navigate("servos", ["calibrate", "nozzle"])}>Calibrate the nozzle</Button>
          <CommandButton name="center">Center the nozzle</CommandButton>
        </>
      }
    >
      <div className={styles.page}>
        <div className={styles.top}>
          {!storable && (
            <Notice tone="warn">
              This flight computer runs the released firmware. It knows only the X/Y mount, moves J6 and J7 in whole degrees from 60° to 120°, and has center, ratio and direction in its source.
              Limits set here are kept on this computer and do not hold in flight. Flash the firmware that came with this ground station to change that.
            </Notice>
          )}
          <MountPanel />
        </div>
        <div className={cx("panes", styles.columns)}>
          <div className={styles.left}>
            <NozzlePanel>
              <SteeringCheck />
            </NozzlePanel>
          </div>
          <Panel
            flush title="One servo at a time"
            meta={
              <span className={styles.keys}>
                <KeyHint keys="1" /> <KeyHint keys="2" /> <KeyHint keys="3" /> or <KeyHint keys="pgdn" /> choose <KeyHint keys="arrowup" /> <KeyHint keys="arrowdown" /> 1°{" "}
                <KeyHint keys="shift" /> 5°{" "}
                {storable && (
                  <>
                    <KeyHint keys="alt" /> 0.1°
                  </>
                )}
              </span>
            }
          >
            {/* Another mount has other numbers, to which edits do not belong. */}
            <div key={kind} onKeyDown={onKeyDown}>
              <NozzleServoCard servo="j6" />
              <NozzleServoCard servo="j7" />
              <ChuteCard />
            </div>
          </Panel>
        </div>
      </div>
    </Page>
  );
}

/** What stands in the way of moving anything, or nothing. In the header, where it is seen wherever the page is scrolled to. */
function Situation() {
  const refusal = useRefusal("servo_hold");
  const powered = useLive((s) => s.servos.powered);
  const text = refusal ?? (powered === false ? "No battery: numbers change here, but no servo moves." : null);
  return (
    text && (
      <span className={styles.situation}>
        <StatusDot tone="warn">{text}</StatusDot>
      </span>
    )
  );
}
