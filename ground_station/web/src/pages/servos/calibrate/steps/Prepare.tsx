import { useState } from "react";
import { Button, Checkbox, ErrorIcon, Notice, SuccessIcon, toast } from "@studio/ui";
import { cx } from "@studio/lib/dom";
import { api } from "@/api/client";
import type { Mount, MountKind, Servos } from "@/api/types";
import { show } from "@/domain/format";
import { Level } from "@/domain/Level";
import { CommandButton, useBoard, useSim } from "@/live";
import { leaningOf } from "../arithmetic";
import { EMPTY } from "../draft";
import { MountView } from "../drawings/MountView";
import type { Step } from "../plan";
import type { Session } from "../session";
import { SimLeaning } from "../SimSight";
import { StepView, Words } from "../StepView";
import styles from "../calibrate.module.css";

const MOUNTS: { kind: MountKind; name: string; about: string; limit: number }[] = [
  { kind: "xy", name: "X/Y mount", about: "One servo pushes the nozzle in x, the other in y.", limit: 5 },
  { kind: "polar", name: "Polar mount", about: "One servo turns the mechanism, the other tilts the nozzle in it.", limit: 5 },
];

const NO_BATTERY = "Connect the battery. On USB alone the numbers change, but no servo moves.";

/** For the steps after the first: whether the battery has gone meanwhile. */
export const batteryGone = (servos: Servos, at: Step): string | null => (servos.powered === false && at.what !== "prepare" ? NO_BATTERY : null);

/** Whether the servos have the power they need. */
export function Power({ servos }: { servos: Servos }) {
  const good = servos.powered === true;
  const Mark = good ? SuccessIcon : ErrorIcon;
  return (
    <p className={styles.check} data-good={good}>
      <Mark size={16} />
      <span>
        {good ? "The battery is connected." : servos.powered === null ? "The board has not said yet whether the battery is connected." : NO_BATTERY}
      </span>
    </p>
  );
}

interface PrepareProps {
  session: Session;
  /** What the operator has ticked. It counts only until the page is left. */
  safe: boolean;
  onSafe: (safe: boolean) => void;
  onStartOver: () => void;
}

export function Prepare({ session, safe, onSafe, onStartOver }: PrepareProps) {
  const { servos, steps, draft } = session;
  const { mount } = servos;
  const [kind, setKind] = useState<MountKind | null>(mount.saved || !servos.storable ? mount.kind : null);
  const settled = !servos.storable || (mount.saved && kind === mount.kind);
  const left = steps.find((s) => s.id === draft.step && s.what !== "prepare");
  const begin = () => !left && session.change({ ...EMPTY, before: { j6: servos.j6, j7: servos.j7, chute: servos.chute } });
  const unless =
    servos.known === "unknown" ? "The board has not said its calibration yet."
    : !settled ? (kind ? "Save the mount first." : "Choose the mount first.")
    : !servos.powered ? "Connect the battery first."
    : !safe ? "Tick that the motor is out first."
    : null;
  return (
    <StepView
      way={session} title={left ? "Go on where you left off" : "Get ready"} drawing={<MountView kind={kind ?? mount.kind} names />}
      next={{ label: left ? `Go on: ${left.group}, ${left.title}` : "Begin", unless, to: left?.id, before: begin }}
      extra={left && <Button onClick={onStartOver}>Start over</Button>}
    >
      <Words>
        <p>Each step moves one servo and asks what you see. Nothing changes on the board until you press a button that says so.</p>
      </Words>
      <h3 className="section">What does the nozzle hang in?</h3>
      {servos.storable ? (
        <>
          <div className={styles.mounts} role="radiogroup" aria-label="Mount">
            {MOUNTS.map((m) => (
              <button key={m.kind} type="button" role="radio" aria-checked={kind === m.kind} className={styles.mount} onClick={() => setKind(m.kind)}>
                <span>
                  <MountView kind={m.kind} />
                </span>
                <span>
                  <strong>{m.name}</strong>
                  <span className="dim">{m.about}</span>
                </span>
              </button>
            ))}
          </div>
          <MountState mount={mount} kind={kind} />
        </>
      ) : (
        <Notice>This firmware only knows the X/Y mount and keeps no calibration. At the end you get the lines for its source. With the firmware of this version the board keeps the calibration itself.</Notice>
      )}
      <SimMount kind={mount.kind} />
      <h3 className="section">On the bench</h3>
      <div className={styles.checks}>
        <Power servos={servos} />
        <Checkbox checked={safe} onChange={onSafe} label="The motor is out, or has no igniter in it, and nothing is in the way of the nozzle" />
      </div>
    </StepView>
  );
}

function MountState({ mount, kind }: { mount: Mount; kind: MountKind | null }) {
  if (kind === null) return <p className={styles.line}>The board has not been told yet. Choose the one you have built.</p>;
  if (kind === mount.kind && mount.saved) return <p className={styles.line}>The board has this mount, with a limit of {mount.limit}° for the nozzle.</p>;
  const { name, limit } = MOUNTS.find((m) => m.kind === kind)!;
  return (
    <CommandButton key={kind} name="save_mount" args={{ kind, limit: kind === mount.kind ? mount.limit : limit, turn: mount.turn }} explain="beside">
      Save on the board: {name}
    </CommandButton>
  );
}

/** The simulated rocket has a mount of its own, which should be the one that is calibrated. */
function SimMount({ kind }: { kind: MountKind }) {
  const sim = useSim();
  if (!sim || sim.mount === kind) return null;
  const change = () => void api.sim({ mount: kind }).catch((error: unknown) => toast.error("The mount could not be changed", error));
  const names = { xy: "an X/Y mount", polar: "a polar mount" };
  return (
    <Notice tone="warn" actions={<Button size="sm" onClick={change}>Give it {names[kind]}</Button>}>
      The nozzle of the simulated rocket hangs in {names[sim.mount]}, but the board believes in {names[kind]}.
    </Notice>
  );
}

/** The marks on the body tube, which the directions of everything else go by. */
export function Marks({ session }: { session: Session }) {
  const lean = useBoard((b) => b.lean);
  const leaning = lean && leaningOf(lean);
  return (
    <StepView way={session} title="Mark the +X and the +Y side" drawing={<Level lean={lean} />} sight={<SimLeaning />} next={{ label: "Both sides are marked" }}>
      <Words>
        <p>The board only knows its own directions, so the tube needs marks that everybody can see.</p>
        <p>Lean the rocket by hand until the dot sits on the line to +X. The side it leans to is +X. Put a strip of tape there, down to the nozzle. Do the same for +Y, a quarter turn further.</p>
      </Words>
      <p className={cx(styles.now, "live")} data-on={leaning !== null || undefined}>
        {leaning ? `It leans ${show(leaning.angle, "angle")} to the ${leaning.side > 0 ? "+" : "−"}${leaning.axis.toUpperCase()} side` : "It stands upright, or leans between two sides"}
      </p>
      <p className="dim">If the marks are there already, go on.</p>
    </StepView>
  );
}
