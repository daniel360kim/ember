import { useState } from "react";
import { cx } from "@studio/lib/dom";
import { Button, CopyIcon, toast } from "@studio/ui";
import type { MountKind } from "@/api/types";
import { show } from "@/domain/format";
import { NozzlePad } from "@/domain/NozzlePad";
import { CommandButton, jog, run, useBoard, useRefusal, useSim } from "@/live";
import { nozzleLine, type NozzleServoName, type Numbers } from "../arithmetic";
import { changes } from "../draft";
import { ServoDial } from "../drawings/ServoDial";
import { SERVO_NAMES } from "../plan";
import type { Session } from "../session";
import { StepView, Words } from "../StepView";
import { Directions } from "./Rotation";
import styles from "../calibrate.module.css";

const SERVOS: NozzleServoName[] = ["j6", "j7"];

/** What the board does not have yet, by servo. Firmware without a memory for it takes only the limits, and only the station keeps them. */
export function unsaved({ servos, numbers }: Session): Record<NozzleServoName, Partial<Numbers> | null> {
  const of = (servo: NozzleServoName) => {
    const { low, high, center, ratio } = numbers[servo];
    const wanted = servos.storable ? { center, ratio, low, high } : { low, high };
    return changes(servos[servo], wanted).length || (servos.storable && !servos[servo].calibrated) ? wanted : null;
  };
  return { j6: of("j6"), j7: of("j7") };
}

export function Save({ session }: { session: Session }) {
  const { servos, kind, numbers } = session;
  const refusal = useRefusal("save_servo");
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<string | null>(null);
  const open = unsaved(session);
  const some = open.j6 !== null || open.j7 !== null;
  const save = async () => {
    setBusy(true);
    setFailure(null);
    for (const servo of SERVOS) {
      if (!open[servo]) continue;
      const { ok, message } = await run("save_servo", { servo, ...open[servo] });
      if (!ok) {
        setFailure(`${SERVO_NAMES[kind][servo]}: ${message}`);
        break;
      }
    }
    setBusy(false);
  };
  return (
    <StepView
      way={session} title={servos.storable ? "Save the numbers on the board" : "Keep the limits for tests"}
      drawing={
        <div className={styles.dials}>
          {SERVOS.map((servo) => (
            <figure key={servo}>
              <ServoDial low={numbers[servo].low} high={numbers[servo].high} center={numbers[servo].center} now={servos.angle[servo]} label={SERVO_NAMES[kind][servo]} />
              <figcaption className="section">{SERVO_NAMES[kind][servo]}</figcaption>
            </figure>
          ))}
        </div>
      }
      next={{ label: "Check the steering", unless: some && servos.storable ? "Save first." : null }}
    >
      <Words>
        {servos.storable ? (
          <p>The board keeps these numbers when it is switched off, and uses them in every test and in flight. Whether each servo turns the right way comes next.</p>
        ) : (
          <p>This firmware cannot keep a calibration. Its limits are kept on this computer and hold for tests from here, not in flight. The rest goes into its source at the end.</p>
        )}
      </Words>
      <Compare kind={kind} from={servos} to={numbers} heads={[servos.storable ? "On the board" : "Until now", "New"]} />
      <div className={styles.row}>
        <Button variant={some ? "primary" : "default"} busy={busy} disabled={refusal !== null || !some} onClick={() => void save()}>
          {servos.storable ? "Save on the board" : "Keep on this computer"}
        </Button>
        <span className={cx(styles.said, failure && styles.failed)} role="status">
          {failure ?? refusal ?? (some ? "Not saved yet." : servos.storable ? "The board has these numbers." : "Kept.")}
        </span>
      </div>
      {kind === "polar" && <Directions numbers={numbers.j6} />}
    </StepView>
  );
}

const ROWS: { name: keyof Numbers; title: string; text: (numbers: Numbers) => string }[] = [
  { name: "center", title: "Center", text: (n) => show(n.center, "servo") },
  { name: "ratio", title: "Servo degrees per degree", text: (n) => n.ratio.toFixed(2) },
  { name: "sign", title: "Direction", text: (n) => (n.sign > 0 ? "forward" : "reversed") },
  { name: "low", title: "Lower limit", text: (n) => show(n.low, "servo") },
  { name: "high", title: "Upper limit", text: (n) => show(n.high, "servo") },
];

/** Two calibrations next to each other. What differs stands out. */
export function Compare({ kind, from, to, heads }: { kind: MountKind; from: Record<NozzleServoName, Numbers>; to: Record<NozzleServoName, Numbers>; heads: [string, string] }) {
  return (
    <table className={styles.compare}>
      <thead>
        <tr>
          <th />
          {SERVOS.map((servo) => (
            <th key={servo} colSpan={2} scope="colgroup">
              {SERVO_NAMES[kind][servo]}
            </th>
          ))}
        </tr>
        <tr>
          <th />
          {SERVOS.flatMap((servo) => heads.map((head) => <th key={servo + head}>{head}</th>))}
        </tr>
      </thead>
      <tbody>
        {ROWS.map(({ name, title, text }) => (
          <tr key={name}>
            <th scope="row">{title}</th>
            {SERVOS.flatMap((servo) => [
              <td key={`${servo}-from`} className="num">{text(from[servo])}</td>,
              <td key={`${servo}-to`} className="num" data-changed={text(from[servo]) !== text(to[servo]) || undefined}>{text(to[servo])}</td>,
            ])}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function Done({ session, onClose }: { session: Session; onClose: () => void }) {
  const { servos, kind, numbers, draft } = session;
  const { limit } = servos.mount;
  const gimbal = useBoard((b) => b.gimbal);
  const sim = useSim();
  const refusal = useRefusal("jog");
  const sides = [
    { label: "+X", x: limit, y: 0 },
    { label: "−X", x: -limit, y: 0 },
    { label: "+Y", x: 0, y: -limit },
    { label: "−Y", x: 0, y: limit },
  ];
  return (
    <StepView
      way={session} title={servos.storable ? "The nozzle is calibrated" : "Put the numbers into the firmware"}
      drawing={
        servos.storable ? (
          <NozzlePad command={gimbal} real={sim?.nozzle} limit={limit} round={kind === "polar"} reading onDrag={jog} onDrop={(x, y) => void run("jog", { x, y })} disabled={refusal} />
        ) : (
          <Lines session={session} />
        )
      }
      extra={<Button variant="primary" onClick={onClose}>Close</Button>}
    >
      {servos.storable ? (
        <>
          <Words>
            <p>The numbers are on the board. Look at the whole once more: send the end of the nozzle to every side and see whether it goes to that mark.</p>
          </Words>
          <div className={styles.row}>
            {sides.map(({ label, x, y }) => (
              <CommandButton key={label} name="jog" args={{ x, y }}>
                To {label}
              </CommandButton>
            ))}
            <CommandButton name="center">Straight</CommandButton>
          </div>
        </>
      ) : (
        <Words>
          <p>
            Replace the line with <code>AxisCal</code> in <code>src/actuators/servos.h</code> of the flight computer with the one at the left, build the firmware and flash it. Then look at the steering once more.
          </p>
          <p>Better: flash the firmware of this version. It keeps a calibration on the board, moves the servos in steps of 0.1°, and knows the polar mount.</p>
        </Words>
      )}
      <Compare kind={kind} from={draft.before ?? servos} to={numbers} heads={["Before", "Now"]} />
      {kind === "polar" && <Directions numbers={numbers.j6} checked />}
    </StepView>
  );
}

const Lines = ({ session: { numbers } }: { session: Session }) => <SourceLines file="src/actuators/servos.h" text={nozzleLine(numbers.j6, numbers.j7)} />;

/** Lines for the source of the firmware. */
export function SourceLines({ file, text }: { file: string; text: string }) {
  const copy = () => navigator.clipboard.writeText(text).then(() => toast.success("Copied"), (error: unknown) => toast.error("Could not copy. Select the lines and press Ctrl C", error));
  return (
    <div className={styles.source}>
      <span className="num dim">{file}</span>
      <pre>{text}</pre>
      <Button icon={CopyIcon} onClick={() => void copy()}>
        Copy
      </Button>
    </div>
  );
}
