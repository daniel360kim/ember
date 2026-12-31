import { useEffect, useState } from "react";
import { cx } from "@studio/lib/dom";
import { Button, Checkbox, LockIcon, Notice, ParachuteIcon, UnlockIcon } from "@studio/ui";
import type { ChuteServo, Servos } from "@/api/types";
import { ConfirmWord } from "@/domain/ConfirmWord";
import { clockTime, show } from "@/domain/format";
import { CommandButton, run, useBoard, useRefusal } from "@/live";
import { useLiveStore } from "@/live/store";
import { chuteLines, releasedBeyond, WHOLE } from "./arithmetic";
import { Frame } from "./Calibrate";
import { changes, chuteNumbersOf, EMPTY, useDrafts, type ChuteDraft, type ChuteNumbers } from "./draft";
import { LatchView } from "./drawings/LatchView";
import { ServoDial } from "./drawings/ServoDial";
import { chuteSteps, type Step } from "./plan";
import { ServoControl } from "./ServoControl";
import type { Way } from "./session";
import { SimChute } from "./SimSight";
import { Steps, type StepState } from "./Steps";
import { batteryGone, Power } from "./steps/Prepare";
import { SourceLines } from "./steps/Save";
import { Outcome, StepView, Words } from "./StepView";
import styles from "./calibrate.module.css";

interface ChuteSession extends Way {
  servos: Servos;
  draft: ChuteDraft;
  numbers: ChuteNumbers;
  before: ChuteServo;
  change: (part: ChuteDraft) => void;
}

export function Chute({ servos, draftKey, onClose }: { servos: Servos; draftKey: string; onClose: () => void }) {
  const drafts = useDrafts.getState();
  const kept = useDrafts((s) => s.drafts[draftKey]) ?? EMPTY;
  const [open, setOpen] = useState("prepare");
  const [safe, setSafe] = useState(false);
  const steps = chuteSteps(servos.storable);
  const at = steps.find((s) => s.id === open) ?? steps[0]!;
  useLockAfterwards();

  const go = (id: string) => {
    setOpen(id);
    if (id !== "prepare") drafts.change(draftKey, { step: id === "done" ? undefined : id });
  };
  const session: ChuteSession = {
    steps, at, go, problem: batteryGone(servos, at), servos, draft: kept.chute, numbers: chuteNumbersOf(servos.chute, kept.chute), before: kept.before?.chute ?? servos.chute,
    change: (part) => drafts.change(draftKey, { chute: { ...(useDrafts.getState().drafts[draftKey] ?? EMPTY).chute, ...part } }),
  };
  const left = steps.find((s) => s.id === kept.step);
  const begin = () => {
    if (!left) drafts.change(draftKey, { ...EMPTY, before: { j6: servos.j6, j7: servos.j7, chute: servos.chute } });
  };
  return (
    <Frame
      title="Calibrate the parachute servo" detail={servos.storable ? "Nothing is saved until you press a button that says so." : "This firmware keeps no calibration."} onClose={onClose}
      steps={<Steps steps={steps} at={at} stateOf={(step) => stateOf(step, session, at.what !== "prepare")} onOpen={go} />}
    >
      <StepOf key={at.id} session={session} prepare={{ safe, onSafe: setSafe, left, begin, startOver: () => drafts.forget(draftKey) }} onClose={onClose} />
    </Frame>
  );
}

interface PrepareProps {
  safe: boolean;
  onSafe: (safe: boolean) => void;
  left: Step | undefined;
  begin: () => void;
  startOver: () => void;
}

function StepOf({ session, prepare, onClose }: { session: ChuteSession; prepare: PrepareProps; onClose: () => void }) {
  switch (session.at.what) {
    case "stowed":
      return <Stowed session={session} />;
    case "released":
      return <Released session={session} />;
    case "save":
      return <Save session={session} />;
    case "test":
      return <Test session={session} />;
    case "done":
      return <Done session={session} onClose={onClose} />;
    default:
      return <Prepare session={session} {...prepare} />;
  }
}

/** What the board does not have yet. */
const isOpen = ({ servos: { chute }, numbers }: ChuteSession): boolean => !chute.saved || changes(chute, numbers).length > 0;

function stateOf(step: Step, session: ChuteSession, begun: boolean): StepState {
  const { draft, servos, numbers, steps } = session;
  const known = (name: "stowed" | "released") => draft[name] !== undefined || servos.chute.saved;
  const index = steps.indexOf(step);
  const saved = !servos.storable || !isOpen(session);
  const closed =
    index === 0 ? null
    : !begun ? "Begin first"
    : index > 1 && !known("stowed") ? "First: Stowed"
    : index > 2 && !known("released") ? "First: Released"
    : step.what !== "save" && index > 3 && !saved ? "Save first"
    : null;
  if (step.what === "stowed" || step.what === "released") return { closed, own: draft[step.what] !== undefined, result: known(step.what) ? show(numbers[step.what], "servo") : undefined };
  return { closed, own: step.what === "save" && saved };
}

const WARNING = "Keep hands and face away from the parachute bay. It may open, and the parachute may come out.";

function Prepare({ session, safe, onSafe, left, begin, startOver }: PrepareProps & { session: ChuteSession }) {
  const { servos } = session;
  const unless =
    servos.known === "unknown" ? "The board has not said its calibration yet."
    : !servos.powered ? "Connect the battery first."
    : !safe ? "Tick that the motor is out first."
    : servos.chuteUnlocked === 0 ? "Unlock the servo first."
    : null;
  return (
    <StepView
      way={session} title={left ? "Go on where you left off" : "Get ready"} drawing={<LatchView released={false} />} sight={<SimChute />}
      next={{ label: left ? `Go on: ${left.title}` : "Begin", unless, to: left?.id, before: begin }} extra={left && <Button onClick={startOver}>Start over</Button>}
    >
      <Words>
        <p>Two angles are needed: one that holds the parachute, and one that lets it go for certain. Pack the bay loosely, so that you see what the latch does.</p>
      </Words>
      <Notice tone="warn">{WARNING}</Notice>
      <h3 className="section">On the bench</h3>
      <div className={styles.checks}>
        <Power servos={servos} />
        <Checkbox checked={safe} onChange={onSafe} label="The motor is out, or has no igniter in it" />
      </div>
      <Lock servos={servos} />
    </StepView>
  );
}

/** The parachute servo moves only for ten minutes after DEPLOY has been typed. */
function Lock({ servos: { chuteUnlocked } }: { servos: Servos }) {
  const refusal = useRefusal("chute_unlock");
  const [asking, setAsking] = useState(false);
  return (
    <div className={styles.lock}>
      {chuteUnlocked > 0 ? <UnlockIcon /> : <LockIcon />}
      <span>
        {chuteUnlocked > 0 ? (
          <>
            Unlocked for <span className="num">{clockTime(chuteUnlocked)}</span> more
          </>
        ) : (
          "The servo is locked, because moving it can let the parachute go."
        )}
      </span>
      <Button disabled={refusal !== null} onClick={() => setAsking(true)}>
        {chuteUnlocked > 0 ? "Unlock again for ten minutes" : "Unlock the servo"}
      </Button>
      {refusal && <span className="dim">{refusal}</span>}
      {asking && (
        <ConfirmWord title="Unlock the parachute servo" word="DEPLOY" action="Unlock" pointless={refusal} onConfirm={(confirm) => run("chute_unlock", { confirm })} onClose={() => setAsking(false)}>
          <p>The servo can be moved for ten minutes. {WARNING}</p>
        </ConfirmWord>
      )}
    </div>
  );
}

/** The control of the servo, or the lock while it is closed. */
function Control({ session: { servos }, positions }: { session: ChuteSession; positions: { label: string; value: number }[] }) {
  if (servos.chuteUnlocked === 0) return <Lock servos={servos} />;
  return <ServoControl servos={servos} servo="chute" label="Parachute servo" positions={positions} needs={WHOLE} />;
}

/** Notes down where the servo stands. */
function SetHere({ session: { servos }, onSet, children }: { session: ChuteSession; onSet: (angle: number) => void; children: string }) {
  const now = servos.angle.chute;
  return (
    <Button disabled={now === null || servos.chuteUnlocked === 0} onClick={() => onSet(now!)}>
      {children}: {show(now, "servo")}
    </Button>
  );
}

/** Next to an angle that nobody has looked for here. */
const origin = ({ saved }: ChuteServo): string => (saved ? "as saved on the board" : "not found yet");

function Stowed({ session }: { session: ChuteSession }) {
  const { draft, numbers, servos, change } = session;
  const known = draft.stowed !== undefined || servos.chute.saved;
  return (
    <StepView
      way={session} title="Find where it holds the parachute" drawing={<LatchView released={false} />} sight={<SimChute />}
      next={{ label: `${draft.stowed === undefined ? "Keep" : "Use"} ${show(numbers.stowed, "servo")}`, unless: known ? null : "Nudge the servo, then press \"It holds here\"." }}
    >
      <Words>
        <p>Nudge the servo until the parachute is held securely: pull at it, shake it, it must not come loose. The servo should not hum there.</p>
      </Words>
      <Control session={session} positions={servos.chute.saved ? [{ label: "On the board", value: servos.chute.stowed }] : []} />
      <div className={styles.row}>
        <SetHere session={session} onSet={(stowed) => change({ stowed })}>
          It holds here
        </SetHere>
      </div>
      <Outcome label="Stowed" value={show(numbers.stowed, "servo")} note={draft.stowed === undefined ? origin(servos.chute) : undefined} />
    </StepView>
  );
}

function Released({ session }: { session: ChuteSession }) {
  const { draft, numbers, servos, change } = session;
  const known = draft.released !== undefined || servos.chute.saved;
  const spare = draft.letsGo !== undefined && draft.released !== undefined ? Math.abs(draft.released - draft.letsGo) : null;
  return (
    <StepView
      way={session} title="Find where it lets go" drawing={<LatchView released />} sight={<SimChute />}
      next={{ label: `${draft.released === undefined ? "Keep" : "Use"} ${show(numbers.released, "servo")}`, unless: known ? null : "Nudge the servo, then press \"It lets go here\"." }}
    >
      <Words>
        <p>Nudge the servo in small steps until the parachute comes free without a pull. {WARNING}</p>
        <p>In flight the servo goes 10° further than that, so that it lets go for certain.</p>
      </Words>
      <Control session={session} positions={[{ label: "Stowed", value: numbers.stowed }, ...(draft.released === undefined ? [] : [{ label: "Released", value: draft.released }])]} />
      <div className={styles.row}>
        <SetHere session={session} onSet={(letsGo) => change({ letsGo, released: releasedBeyond(numbers.stowed, letsGo) })}>
          It lets go here
        </SetHere>
        {draft.letsGo !== undefined && (
          <SetHere session={session} onSet={(released) => change({ released })}>
            Use exactly this
          </SetHere>
        )}
      </div>
      <Outcome label="Released" value={show(numbers.released, "servo")} note={draft.released === undefined ? origin(servos.chute) : `it let go at ${show(draft.letsGo, "servo")}`}>
        {spare !== null && spare < 5 && "Very little to spare. Go a little further if there is room."}
      </Outcome>
    </StepView>
  );
}

const ROWS: { name: keyof ChuteNumbers; title: string }[] = [
  { name: "stowed", title: "Stowed" },
  { name: "released", title: "Released" },
  { name: "low", title: "Lower limit" },
  { name: "high", title: "Upper limit" },
];

function Compare({ from, to, heads }: { from: ChuteNumbers; to: ChuteNumbers; heads: [string, string] }) {
  return (
    <table className={styles.compare}>
      <thead>
        <tr>
          <th />
          {heads.map((head) => (
            <th key={head}>{head}</th>
          ))}
        </tr>
      </thead>
      <tbody>
        {ROWS.map(({ name, title }) => (
          <tr key={name}>
            <th scope="row">{title}</th>
            <td className="num">{show(from[name], "servo")}</td>
            <td className="num" data-changed={show(from[name], "servo") !== show(to[name], "servo") || undefined}>{show(to[name], "servo")}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Save({ session }: { session: ChuteSession }) {
  const { servos, numbers } = session;
  const refusal = useRefusal("save_servo");
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<string | null>(null);
  const open = isOpen(session);
  const save = async () => {
    setBusy(true);
    const saved = await run("save_servo", { servo: "chute", ...numbers });
    // Then it stands where it holds the parachute, also by the new numbers.
    const { ok, message } = saved.ok ? await run("chute_stow") : saved;
    setFailure(ok ? null : message);
    setBusy(false);
  };
  return (
    <StepView
      way={session} title="Save the angles on the board"
      drawing={<ServoDial low={numbers.low} high={numbers.high} now={servos.angle.chute} label="The way of the parachute servo" />} sight={<SimChute />}
      next={{ label: "Test it", unless: open ? "Save first." : null }}
    >
      <Words>
        <p>The board keeps the angles when it is switched off, and uses them in flight. The limits lie just outside of them. After saving, the servo goes to the angle that holds the parachute.</p>
      </Words>
      <Compare from={servos.chute} to={numbers} heads={["On the board", "New"]} />
      <div className={styles.row}>
        <Button variant={open ? "primary" : "default"} busy={busy} disabled={refusal !== null || !open} onClick={() => void save()}>
          Save on the board
        </Button>
        <span className={cx(styles.said, failure && styles.failed)} role="status">
          {failure ?? refusal ?? (open ? "Not saved yet." : "The board has these angles.")}
        </span>
      </div>
    </StepView>
  );
}

function Test({ session }: { session: ChuteSession }) {
  const { servos, numbers, go } = session;
  const deployed = useBoard((b) => b.deployed);
  const refusal = useRefusal("deploy_test");
  const [asking, setAsking] = useState(false);
  const [tested, setTested] = useState(false);
  const [bad, setBad] = useState(false);
  const test = async (confirm: string) => {
    const answer = await run("deploy_test", { confirm });
    if (answer.ok) setTested(true);
    return answer;
  };
  return (
    <StepView
      way={session} title="Test it" drawing={<LatchView released={Boolean(deployed)} />} sight={<SimChute />}
      next={{ label: "It let go, and holds again", unless: tested || !servos.storable ? null : "Test it first." }}
      extra={<Button disabled={!tested && servos.storable} onClick={() => setBad(true)}>It did not</Button>}
    >
      {servos.storable ? (
        <>
          <Words>
            <p>The servo goes to the angle for released as it will in flight, waits for three seconds, and holds again. {WARNING}</p>
          </Words>
          <div className={styles.row}>
            <Button variant="danger" icon={ParachuteIcon} disabled={refusal !== null} onClick={() => setAsking(true)}>
              Release for three seconds
            </Button>
            <span className={styles.said} role="status">
              {refusal ?? (deployed ? "Released. The servo goes back after three seconds." : tested ? "The servo is back where it holds the parachute." : "")}
            </span>
          </div>
        </>
      ) : (
        <>
          <Words>
            <p>The test of this firmware uses its own angles, not the new ones. So send the servo to both by hand. {WARNING}</p>
          </Words>
          <Control session={session} positions={[{ label: "Stowed", value: numbers.stowed }, { label: "Released", value: numbers.released }]} />
        </>
      )}
      {bad && (
        <Notice
          tone="warn"
          actions={
            <span className={styles.row}>
              <Button size="sm" onClick={() => go("released")}>It did not let go</Button>
              <Button size="sm" onClick={() => go("stowed")}>It does not hold</Button>
            </span>
          }
        >
          What went wrong?
        </Notice>
      )}
      {asking && (
        <ConfirmWord title="Test the parachute servo" word="DEPLOY" action="Release" pointless={refusal} onConfirm={test} onClose={() => setAsking(false)}>
          <p>The servo releases the parachute for three seconds and then holds again. {WARNING}</p>
        </ConfirmWord>
      )}
    </StepView>
  );
}

function Done({ session, onClose }: { session: ChuteSession; onClose: () => void }) {
  const { servos, numbers, before } = session;
  const { storable, chuteUnlocked, chuteOpen } = servos;
  // Firmware without a memory goes by its own angle for stowed, not by the one that was found here.
  const astray = storable ? chuteOpen : servos.angle.chute !== numbers.stowed;
  return (
    <StepView
      way={session} title={storable ? "The parachute servo is calibrated" : "Put the angles into the firmware"}
      drawing={
        storable ? (
          <ServoDial low={numbers.low} high={numbers.high} now={servos.angle.chute} label="The way of the parachute servo" />
        ) : (
          <SourceLines file="include/pins.h" text={chuteLines(numbers.stowed, numbers.released)} />
        )
      }
      sight={<SimChute />} extra={<Button variant="primary" onClick={onClose}>Close</Button>}
    >
      {!storable && (
        <Words>
          <p>Replace the two lines in <code>include/pins.h</code> of the flight computer with those at the left, build the firmware and flash it.</p>
          <p>Better: flash the firmware of this version. It keeps the angles on the board and moves the servo in steps of 0.1°.</p>
        </Words>
      )}
      {storable && <Compare from={before} to={numbers} heads={["Before", "Now"]} />}
      {astray && (
        <Notice
          tone="warn"
          actions={
            storable ? (
              <CommandButton name="chute_stow" size="sm">Stow it</CommandButton>
            ) : (
              <CommandButton name="servo_hold" args={{ servo: "chute", angle: numbers.stowed }} size="sm">Stow it</CommandButton>
            )
          }
        >
          The servo does not stand where it holds the parachute.
        </Notice>
      )}
      <div className={styles.lock}>
        {chuteUnlocked > 0 ? <UnlockIcon /> : <LockIcon />}
        <span>{chuteUnlocked > 0 ? "The servo is still unlocked. It is locked when you close this." : "The servo is locked."}</span>
        {chuteUnlocked > 0 && <CommandButton name="chute_lock">Lock it now</CommandButton>}
      </div>
    </StepView>
  );
}

/** Whoever leaves locks the servo again. It is not moved, because there may be hands in the bay. */
function useLockAfterwards(): void {
  useEffect(
    () => () => {
      if (useLiveStore.getState().state?.servos.chuteUnlocked) void run("chute_lock");
    },
    [],
  );
}
