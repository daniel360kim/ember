import { useEffect, useRef, useState } from "react";
import { Button, Notice, SuccessIcon } from "@studio/ui";
import { cx } from "@studio/lib/dom";
import { show } from "@/domain/format";
import { NozzlePad } from "@/domain/NozzlePad";
import { ResultText, run, useBoard, useCommand } from "@/live";
import { leaningOf, servoFor, type Axis, type Seen } from "../arithmetic";
import { LeanView } from "../drawings/LeanView";
import { SERVO_NAMES } from "../plan";
import { steeringArgs, type Session } from "../session";
import { SimSteering } from "../SimSight";
import { StepView, Words } from "../StepView";
import styles from "../calibrate.module.css";

const ANSWERS: { seen: Seen; label: string }[] = [
  { seen: "away", label: "It moves away" },
  { seen: "toward", label: "It moves the same way" },
  { seen: "sideways", label: "It moves sideways" },
];

const markOf = (axis: Axis, side: 1 | -1) => `${side > 0 ? "+" : "−"}${axis.toUpperCase()}`;

/** Whether the nozzle steers to the right side. Only somebody who looks at it can tell. */
export function Steering({ session }: { session: Session }) {
  const { servos, kind, draft } = session;
  const { mount, steering } = servos;
  const lean = useBoard((b) => b.lean);
  const gimbal = useBoard((b) => b.gimbal);
  const { run: steer, refusal, result, busy } = useCommand("steering");
  const started = useRef(false);
  useEffect(
    () => () => {
      if (started.current) void run("steering", { on: false });
    },
    [],
  );
  const start = async (with_: Session = session) => {
    started.current = (await steer(steeringArgs(with_))).ok;
  };
  const stop = () => {
    started.current = false;
    void steer({ on: false });
  };

  // With a polar mount the order matters: the rotation can only be judged once the tilt is right.
  const axis: Axis = draft.seen.x === "away" ? "y" : "x";
  const finished = draft.seen.x === "away" && draft.seen.y === "away";
  const leaning = lean && leaningOf(lean);
  const along = leaning?.axis === axis ? leaning : null;
  const say = (seen: Seen | undefined) => session.change({ seen: { ...draft.seen, [axis]: seen } });
  const unless = !steering ? "Let the nozzle follow first." : !along ? `Lean the rocket to the ${markOf(axis, 1)} or the ${markOf(axis, -1)} side first, by 5° or more.` : null;
  return (
    <StepView
      way={session} title="Check that it steers the right way" drawing={<LeanView />} sight={<SimSteering limit={mount.limit} round={kind === "polar"} />}
      next={{ label: "Finish", unless: finished ? null : "Answer for X and for Y first." }}
      extra={steering ? <Button onClick={stop}>Stop the steering</Button> : undefined}
    >
      <Words>
        <p>Here the nozzle follows the lean of the rocket, as it does in flight. Lean the rocket by hand and watch the end of the real nozzle: it has to move away from the side the nose leans to. That way the thrust pushes the tail back under the nose.</p>
      </Words>
      {!steering && !finished && (
        <div className={styles.row}>
          <Button variant="primary" busy={busy} disabled={refusal !== null} onClick={() => void start()}>
            Let the nozzle follow the lean
          </Button>
          <span className={styles.said}>{refusal ?? (result && <ResultText result={result} />)}</span>
        </div>
      )}
      <ol className={styles.axes}>
        {(["x", "y"] as const).map((a) => (
          <li key={a} data-state={draft.seen[a] === "away" ? "right" : a === axis ? "now" : "later"}>
            {draft.seen[a] === "away" && <SuccessIcon size={15} />}
            {draft.seen[a] === "away" ? `${a.toUpperCase()} steers the right way` : `Lean it to the ${markOf(a, 1)} or the ${markOf(a, -1)} side`}
            {draft.seen[a] === "away" && !finished && a === "x" && (
              <Button size="sm" variant="quiet" onClick={() => session.change({ seen: {} })}>
                Look again
              </Button>
            )}
          </li>
        ))}
      </ol>
      {!finished && (
        <div className={styles.watch}>
          <div>
            <NozzlePad command={gimbal} lean={lean} limit={mount.limit} round={kind === "polar"} />
          </div>
          <div className={styles.question}>
            <p className={cx(styles.now, "live")} data-on={along !== null || undefined}>
              {!leaning ? "It stands upright, or leans between two sides." : `It leans ${show(leaning.angle, "angle")} to the ${markOf(leaning.axis, leaning.side)} side.`}
              {along && steering && ` The end of the nozzle has to go to ${markOf(axis, along.side === 1 ? -1 : 1)}.`}
            </p>
            <p>What does the end of the real nozzle do?</p>
            <div className={styles.row}>
              {ANSWERS.map(({ seen, label }) => (
                <Button key={seen} disabled={unless !== null} aria-pressed={draft.seen[axis] === seen} className={cx(draft.seen[axis] === seen && styles.here)} onClick={() => say(seen)}>
                  {label}
                </Button>
              ))}
            </div>
            <p className={styles.said}>{unless}</p>
          </div>
        </div>
      )}
      {draft.seen[axis] === "toward" && <Reverse key={axis} session={session} axis={axis} onReversed={(next) => (say(undefined), !servos.storable && steering && void start(next))} />}
      {draft.seen[axis] === "sideways" && <Sideways session={session} />}
      {finished && <Notice tone="ok">The nozzle steers the right way in both directions.</Notice>}
    </StepView>
  );
}

/** The servo turns the wrong way: its direction is saved the other way around. */
function Reverse({ session, axis, onReversed }: { session: Session; axis: Axis; onReversed: (session: Session) => void }) {
  const { servos, kind, numbers } = session;
  const servo = servoFor(kind, axis);
  const [failure, setFailure] = useState<string | null>(null);
  const sign = numbers[servo].sign === 1 ? -1 : 1;
  const reverse = async () => {
    if (servos.storable) {
      const { ok, message } = await run("save_servo", { servo, sign });
      if (!ok) return setFailure(message);
    } else {
      session.changeServo(servo, { sign });
    }
    onReversed({ ...session, numbers: { ...numbers, [servo]: { ...numbers[servo], sign } } });
  };
  return (
    <Notice tone="warn" actions={<Button size="sm" onClick={() => void reverse()}>{servos.storable ? "Reverse it and save" : "Reverse it"}</Button>}>
      {failure ?? `Then ${SERVO_NAMES[kind][servo]} turns the wrong way. Reverse it, and look again.`}
    </Notice>
  );
}

function Sideways({ session }: { session: Session }) {
  const { kind, numbers, change, go } = session;
  if (kind === "polar") {
    return (
      <Notice tone="warn" actions={<Button size="sm" onClick={() => (change({ seen: {} }), go("j6.along"))}>Go to "Along X"</Button>}>
        Then the rotation was lined up with the Y marks instead of the X marks, or the plugs of J6 and J7 are swapped.
      </Notice>
    );
  }
  // The numbers belong to a servo and its linkage, and move to the other plug together with it.
  const swap = () => {
    const of = ({ center, ratio, low, high, sign }: (typeof numbers)["j6"]) => ({ center, ratio, low, high, ...(!session.servos.storable && { sign }) });
    change({ j6: of(numbers.j7), j7: of(numbers.j6), seen: {} });
    go("save");
  };
  return (
    <Notice tone="warn" actions={<Button size="sm" onClick={swap}>I have swapped them</Button>}>
      Then J6 and J7 are swapped. Pull the battery, swap the two plugs, and connect the battery again. Their numbers have to be swapped too: save them once more after that.
    </Notice>
  );
}
