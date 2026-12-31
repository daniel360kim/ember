import { cx } from "@studio/lib/dom";
import { Button, Field, Notice, NumberField } from "@studio/ui";
import { show } from "@/domain/format";
import { useRefusal } from "@/live";
import { judgeTurn, lostOf, reachOf, TOOTH, turnedTo, turnToMeasure, WHOLE, type Numbers } from "../arithmetic";
import { ServoDial } from "../drawings/ServoDial";
import { TopView } from "../drawings/TopView";
import { MIDDLE, SERVO_NAMES } from "../plan";
import { ServoControl, useHold } from "../ServoControl";
import type { Session } from "../session";
import { SimPlane } from "../SimSight";
import { Outcome, StepView, Words } from "../StepView";
import { CenterFound, centersOf, LeaveIt } from "./Deflecting";
import styles from "../calibrate.module.css";

/** The steps of the servo that turns the mechanism of a polar mount. The nozzle is tilted meanwhile, so that its direction shows. */

const NAME = SERVO_NAMES.polar.j6;

/** Wherever the mount is held, one of the teeth fits within half a tooth of the middle. */
const FITS = [MIDDLE - Math.ceil(TOOTH / 2), MIDDLE + Math.ceil(TOOTH / 2)] as const;

/** The horn goes on while the mount is held at its zero, by a key or by hand. So the servo gives way until the teeth fit, not the mount. */
export function TurnHorn({ session }: { session: Session }) {
  const { servos, draft } = session;
  const at = draft.j6.horn ?? MIDDLE;
  return (
    <StepView
      way={session} title="Put the horn on at the zero" sight={<SimPlane />}
      drawing={<TopView label="The nozzle tilts along the line of the X marks" planes={[{ angle: 0, as: "goal" }]} />}
      next={{ label: "The horn is on, the key is out", before: () => session.changeServo("j6", { trying: at, center: undefined }) }}
      extra={<Button onClick={() => session.go("j6.along")}>It was on well already</Button>}
    >
      <Words>
        <p>Undo the screw in the middle of the horn and pull the horn off. Turn the mount by hand until the nozzle tilts along the line of the two X marks, and hold it there. If it has a hole for an alignment key, put the key in.</p>
        <p>Nudge the servo until the teeth fit and the horn slips on. It never takes more than 9° to either side. Then put the screw in and take the key out.</p>
      </Words>
      <ServoControl servos={servos} servo="j6" label={NAME} value={at} onStands={(horn) => session.changeServo("j6", { horn })} positions={[{ label: "Middle", value: MIDDLE }]} within={FITS} />
      <Outcome label="Zero of the rotation" value={show(at, "servo")} note="once the horn is on" />
      <Notice tone="warn">With the horn on, the servo turns the mount. Do not nudge it while the key is in.</Notice>
      <LeaveIt servos={servos} servo="j6" />
    </StepView>
  );
}

/** Where to begin the search for the ends. */
const NEAR = [
  { label: "Near the lower end", value: 15 },
  { label: "Middle", value: 90 },
  { label: "Near the upper end", value: 165 },
];

export function Ends({ session }: { session: Session }) {
  const { servos, numbers } = session;
  const own = numbers.j6;
  const now = servos.angle.j6;
  const middle = (own.low + own.high) / 2;
  const refusal = useRefusal("servo_hold");
  const set = (key: "low" | "high") => (
    <div className={styles.end}>
      <span className="section">{key === "low" ? "Lower end" : "Upper end"}</span>
      <span className={cx("num", styles.result)}>{show(own[key], "servo")}</span>
      <Button
        size="sm" disabled={refusal !== null || now === null || (key === "low" ? now >= middle : now <= middle) || now === own[key]}
        onClick={() => session.changeServo("j6", { [key]: now! })}
      >
        Set here{now !== null && `: ${show(now, "servo")}`}
      </Button>
    </div>
  );
  return (
    <StepView
      way={session} title="Find both ends of the rotation" sight={<SimPlane />} drawing={<ServoDial low={own.low} high={own.high} now={now} label="The way of the rotation servo" />}
      next={{ label: "Use these ends", before: () => session.changeServo("j6", { low: own.low, high: own.high }) }}
    >
      <Words>
        <p>Turn towards 0° in small steps until the nozzle no longer follows, or the servo hums. Go back until it follows again, and set the end there. Then do the same towards 180°.</p>
        <p>If it follows all the way, leave the ends at 0° and 180°.</p>
      </Words>
      <ServoControl servos={servos} servo="j6" label={NAME} positions={NEAR.filter((p) => p.value > servos.j6.low && p.value < servos.j6.high)} needs={WHOLE} />
      <div className={styles.endRows}>
        {set("low")}
        {set("high")}
      </div>
    </StepView>
  );
}

export function Along({ session }: { session: Session }) {
  const { servos, numbers, draft } = session;
  const own = numbers.j6;
  const at = draft.j6.trying ?? own.center;
  return (
    <StepView
      way={session} title="Set the zero of the rotation" sight={<SimPlane />}
      drawing={<TopView label="The nozzle tilts along the line of the X marks" planes={[{ angle: 14, as: "ghost" }, { angle: -14, as: "ghost" }, { angle: 0, as: "goal" }]} />}
      next={{ label: "This is the zero", before: () => session.changeServo("j6", { center: at, trying: undefined }) }}
    >
      <Words>
        <p>The zero is where the nozzle tilts exactly along the line from one X mark to the other, to the +X or to the −X side. Look along the tube from the tail, and nudge the servo until it does.</p>
        <p>If your mount has a hole for an alignment key, the key slides in there without force. Take it out before the servo moves.</p>
      </Words>
      <ServoControl servos={servos} servo="j6" label={NAME} value={at} onStands={(trying) => session.changeServo("j6", { trying })} positions={centersOf(session, "j6")} within={[own.low, own.high]} />
      <CenterFound session={session} servo="j6" />
    </StepView>
  );
}

/** Servo degrees from the center from which on a turn counts as one. */
const TURNED = 20;

export function Turn({ session }: { session: Session }) {
  const { servos, numbers, draft } = session;
  const own = numbers.j6;
  const { angle, seen } = draft.j6.turned ?? { angle: null, seen: turnToMeasure(own) };
  const refusal = useRefusal("servo_hold");
  const change = (turned: { angle: number | null; seen: number }) => {
    const ratio = turned.angle === null ? undefined : (judgeTurn(turned.angle - own.center, turned.seen).ratio ?? undefined);
    session.changeServo("j6", { turned, ratio });
  };
  const onStands = (stands: number) => change({ angle: Math.abs(stands - own.center) >= TURNED ? stands : null, seen });
  const { hold, problem } = useHold("j6", onStands);
  const judged = angle === null ? null : judgeTurn(angle - own.center, seen);
  const measured = draft.j6.ratio !== undefined;
  const target = turnedTo({ ...own, ratio: servos.j6.ratio }, seen);
  return (
    <StepView
      way={session} title="Turn it by a quarter" sight={<SimPlane />}
      drawing={<TopView label="The nozzle tilts along the line of the Y marks" planes={[{ angle: 0, as: "ghost" }, { angle: 90, as: "goal" }]} quarter />}
      next={{ label: measured ? `Use ${own.ratio.toFixed(3)}` : `Keep ${own.ratio.toFixed(3)}`, unless: measured || servos.j6.saved ? null : "Turn it, then nudge until it is right." }}
    >
      <Words>
        <p>Send the servo off, then nudge it until the nozzle tilts exactly along the line of the Y marks. That is a quarter turn, 90°, from the line of the X marks. A set square shows it best.</p>
        <p>If the servo ends before that, choose 45°, or measure with a protractor how far it has turned and type that.</p>
      </Words>
      <div className={styles.row}>
        <Field label="Turned, as seen on the rocket">
          {(id) => <NumberField id={id} value={seen} meta={{ unit: "deg" }} min={20} max={120} onChange={(value) => value && change({ angle, seen: value })} className={styles.number} />}
        </Field>
        {[90, 45].map((value) => (
          <Button key={value} size="sm" aria-pressed={seen === value} className={cx(seen === value && styles.here)} onClick={() => change({ angle, seen: value })}>
            {value}°
          </Button>
        ))}
        <Button disabled={refusal !== null} onClick={() => hold(target)}>
          Send it to about {show(target, "servo")}
        </Button>
      </div>
      {problem && <p className={styles.failed}>{problem}</p>}
      <ServoControl servos={servos} servo="j6" label={NAME} onStands={onStands} value={angle ?? undefined} positions={[{ label: "Along X", value: own.center }]} within={[own.low, own.high]} />
      <Outcome label="Servo degrees for one degree of rotation" value={own.ratio.toFixed(3)} note={measured ? undefined : servos.j6.saved ? "as saved on the board" : "not measured yet"}>
        {judged?.doubt}
      </Outcome>
      {(measured || servos.j6.saved) && <Directions numbers={own} />}
    </StepView>
  );
}

/** What the rotation reaches, and why it is not bad when that is not everything. On which side something is missing depends on `sign`, so it is drawn only once that is `checked`. */
export function Directions({ numbers, checked = false }: { numbers: Numbers; checked?: boolean }) {
  const lost = lostOf(reachOf(numbers));
  if (lost < 0.5) return <Notice tone="ok">The nozzle reaches every direction.</Notice>;
  return (
    <div className={checked ? styles.directions : undefined}>
      {checked && <TopView label="Directions that the nozzle does not reach" reach={reachOf(numbers)} />}
      <Notice>
        {Math.round(lost)}° of the 180° of directions are out of reach, {checked ? "marked in the picture" : "near the Y marks"}. That is not dramatic: there the nozzle goes to the nearest direction it reaches.
      </Notice>
    </div>
  );
}
