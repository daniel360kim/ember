import { Button, Field, NumberField, Segmented } from "@studio/ui";
import { cx } from "@studio/lib/dom";
import { show } from "@/domain/format";
import type { NamedPosition } from "@/domain/StepField";
import { useRefusal } from "@/live";
import { fromGauge, fromRuler, judgeTravel, nozzleRoom, proposedLimits, RELEASED_FIRMWARE, TOOTH, travelFor, WHOLE, type NozzleServoName } from "../arithmetic";
import type { TravelNotes } from "../draft";
import { HornView } from "../drawings/HornView";
import { ServoDial } from "../drawings/ServoDial";
import { SideView } from "../drawings/SideView";
import { TopView } from "../drawings/TopView";
import { MIDDLE, SERVO_NAMES } from "../plan";
import { Holds, ServoControl, useHold } from "../ServoControl";
import type { Session } from "../session";
import { SimPlane, SimSide } from "../SimSight";
import { Outcome, StepView, Words } from "../StepView";
import styles from "../calibrate.module.css";

/** The steps of a servo that deflects or tilts the nozzle, and the horn of every servo. */
interface ServoStepProps {
  session: Session;
  servo: NozzleServoName;
}

const alongOf = ({ kind }: Session, servo: NozzleServoName) => (kind === "polar" ? "tilt" : servo === "j6" ? "x" : "y");
const rightOf = ({ kind }: Session, servo: NozzleServoName) => (kind === "polar" ? undefined : servo === "j6" ? "+X" : "+Y");
/** "from the board" next to a number that nobody has measured here. */
const origin = (own: boolean, saved: boolean): string => (own ? "" : saved ? "as saved on the board" : "not measured yet");

export function Horn({ session, servo }: ServoStepProps) {
  const { servos, kind } = session;
  const rotation = kind === "polar" && servo === "j6";
  // Everything but the ends of the rotation goes by the horn, so it has to be found again.
  const seated = () => session.changeServo(servo, { trying: MIDDLE, center: undefined, ...(!rotation && AGAIN) });
  return (
    <StepView
      way={session} title="Put the horn on straight"
      drawing={rotation ? <TopView label="The nozzle tilts along the X marks" planes={[{ angle: TOOTH, as: "ghost" }, { angle: -TOOTH, as: "ghost" }, { angle: 0, as: "goal" }]} /> : <HornView />}
      sight={rotation ? <SimPlane /> : <SimSide along={alongOf(session, servo)} />}
      next={{ label: "The horn is on", before: seated }}
      extra={
        <Button onClick={() => session.go(`${servo}.${rotation ? "ends" : "straight"}`)}>
          It was on well already
        </Button>
      }
    >
      <Words>
        <p>The servo holds the middle of its way, 90°. Undo the screw in the middle of the horn and pull the horn off.</p>
        {rotation ? (
          <p>Put it back so that the nozzle tilts along the line of the two X marks, as close as the teeth allow. The nozzle is tilted now so that you can see the direction.</p>
        ) : (
          <p>Put it back so that it stands at a right angle to its rod while you hold the nozzle straight.</p>
        )}
        <p>It only fits in steps of 17°, so it will not be exact. Take the closest one. The next steps do the rest.</p>
      </Words>
      <Holds servos={servos} servo={servo} angle={MIDDLE} />
      {servos[servo].saved && <p className="dim">The board has a center of {show(servos[servo].center, "servo")} for this servo. If nobody has touched the horn since, leave it on.</p>}
    </StepView>
  );
}

/** The limits follow from center and ratio, so they have to be looked at again after a change of those. */
const AGAIN = { low: undefined, high: undefined };

/** Centers that are known already, to go back to. */
export const centersOf = ({ servos, draft }: Session, servo: NozzleServoName): NamedPosition[] => {
  const { center } = draft[servo];
  return [...(center === undefined ? [] : [{ label: "Found before", value: center }]), ...(servos[servo].saved ? [{ label: "On the board", value: servos[servo].center }] : [])];
};

/** The center as it is about to be taken. */
export function CenterFound({ session: { servos, draft, numbers }, servo }: ServoStepProps) {
  const { trying, center } = draft[servo];
  const note = trying !== undefined ? "not confirmed yet" : center !== undefined ? undefined : servos[servo].saved ? "as saved on the board" : "not found yet";
  return <Outcome label="Center" value={show(trying ?? numbers[servo].center, "servo")} note={note} />;
}

/** Close to a limit of the board, there has to be room to look for the center. */
const LOOK = 20;

export function Straight({ session, servo }: ServoStepProps) {
  const { servos, kind, numbers, draft } = session;
  const { center } = numbers[servo];
  const board = servos[servo];
  const at = draft[servo].trying ?? center;
  const confirm = () => session.changeServo(servo, { center: at, trying: undefined, ...(at !== center && AGAIN) });
  const near = at - board.low < 3 || board.high - at < 3;
  return (
    <StepView
      way={session} title="Make the nozzle straight"
      drawing={<SideView label="The nozzle in one line with the body tube" nozzles={[{ angle: 8, as: "ghost" }, { angle: -8, as: "ghost" }, { angle: 0, as: "goal" }]} right={rightOf(session, servo)} />}
      sight={<SimSide along={alongOf(session, servo)} />}
      next={{ label: "It is straight", before: confirm }}
    >
      <Words>
        <p>Nudge the servo until the nozzle is in one line with the body tube. For the last bit, hold a ruler along the tube: the gap to the nozzle has to be the same on both sides. If several steps look straight, take the middle one.</p>
        {kind === "xy" ? (
          <p>
            This servo moves the end of the nozzle along the {servo === "j6" ? "X" : "Y"} marks. If it moves the other way across, the plugs of J6 and J7 are swapped.
          </p>
        ) : (
          <p>To be sure, turn it around: the end of a straight nozzle stays where it is.</p>
        )}
      </Words>
      {kind === "polar" && <TurnAround session={session} />}
      <ServoControl
        servos={servos} servo={servo} label={SERVO_NAMES[kind][servo]} value={at} onStands={(trying) => session.changeServo(servo, { trying })} positions={centersOf(session, servo)}
        needs={near ? [at - LOOK, at + LOOK] : undefined}
      />
      <CenterFound session={session} servo={servo} />
    </StepView>
  );
}

/** How far to turn the rotation to either side, to see whether the nozzle runs true. */
const AROUND = 70;

function TurnAround({ session: { servos } }: { session: Session }) {
  const refusal = useRefusal("servo_hold");
  const { hold, problem } = useHold("j6");
  const { low, high } = servos.j6;
  const middle = (low + high) / 2;
  return (
    <div className={styles.row}>
      <Button size="sm" disabled={refusal !== null} onClick={() => hold(Math.max(low, middle - AROUND))}>
        Turn it one way
      </Button>
      <Button size="sm" disabled={refusal !== null} onClick={() => hold(Math.min(high, middle + AROUND))}>
        Turn it the other way
      </Button>
      {problem && <span className={styles.failed}>{problem}</span>}
    </div>
  );
}

const PLACES: { key: "one" | "other"; side: 1 | -1; name: string }[] = [
  { key: "one", side: 1, name: "Side 1" },
  { key: "other", side: -1, name: "Side 2" },
];

export function Travel({ session, servo }: ServoStepProps) {
  const { servos, numbers, draft, kind } = session;
  const { center, ratio } = numbers[servo];
  const board = servos[servo];
  const own = draft[servo];
  const refusal = useRefusal("servo_hold");
  const { hold, problem } = useHold(servo);
  const measured = board.saved || own.ratio !== undefined;
  const notes: TravelNotes = own.travel ?? {
    by: travelFor(center, ratio, measured, [board.low, board.high]), method: "gauge", straight: 0, one: null, other: null, distance: null, length: null,
  };
  const judged = judge(notes);
  const change = (part: Partial<TravelNotes>) => {
    const travel = { ...notes, ...part };
    session.changeServo(servo, { travel, ratio: judge(travel)?.ratio ?? undefined, ...AGAIN });
  };
  const now = servos.angle[servo];
  const place = (angle: number) => {
    const here = now !== null && Math.abs(now - angle) < servos.step;
    return (
      <Button size="sm" disabled={refusal !== null} aria-pressed={here} className={cx("num", here && styles.here)} onClick={() => hold(angle)}>
        {show(angle, "servo")}
      </Button>
    );
  };
  const better = own.ratio !== undefined ? travelFor(center, own.ratio, true, [board.low, board.high]) : null;
  const ruler = notes.method === "ruler";
  return (
    <StepView
      way={session} title="Measure how far the nozzle moves"
      drawing={<SideView label="The nozzle to one side and to the other" nozzles={[{ angle: -9, as: "ghost" }, { angle: 9, as: "ghost" }]} measure={notes.method} right={rightOf(session, servo)} />}
      sight={<SimSide along={alongOf(session, servo)} ruler={ruler ? (notes.length ?? undefined) : undefined} />}
      next={{
        label: `${own.ratio !== undefined ? "Use" : "Keep"} ${ratio.toFixed(2)}`,
        unless: measured ? null : ruler ? "Type the distance and the length first." : "Type what the gauge shows at both sides first.",
      }}
    >
      <Words>
        <p>
          {ruler
            ? "Send the servo to both sides and mark each time where the end of the nozzle is. Type how far apart the two marks are, and how far the end is from the pivot of the nozzle."
            : "Hold an angle gauge to the nozzle; a phone with a level app is one. Set it to zero while the nozzle is straight. Then send the servo to both sides and type what the gauge shows."}
        </p>
      </Words>
      <div className={styles.row}>
        <Segmented label="Measure with" value={notes.method} options={[{ value: "gauge", label: "Angle gauge" }, { value: "ruler", label: "Ruler" }]} onChange={(method) => change({ method })} />
      </div>
      <div className={styles.table} role="group" aria-label="Measurement">
        <span className="section">Send the servo to</span>
        <span className="section">{ruler ? "What to do there" : "The gauge shows"}</span>
        {place(center)}
        {ruler ? <span className="dim">Straight. Nothing to do.</span> : <Reading name="Straight" value={notes.straight} onChange={(straight) => change({ straight: straight ?? 0 })} />}
        {PLACES.map(({ key, side, name }) => (
          <Row key={key} button={place(center + side * notes.by)}>
            {ruler ? <span className="dim">{name}. Mark the end of the nozzle.</span> : <Reading name={name} value={notes[key]} onChange={(value) => change({ [key]: value })} />}
          </Row>
        ))}
      </div>
      {ruler && (
        <div className={styles.row}>
          <Field label="Distance between the marks">
            {(id) => <NumberField id={id} value={notes.distance} onChange={(distance) => change({ distance })} meta={MILLIMETERS} min={0} max={0.2} nullable className={styles.number} />}
          </Field>
          <Field label="Length from the pivot to the end">
            {(id) => <NumberField id={id} value={notes.length} onChange={(length) => change({ length })} meta={MILLIMETERS} min={0.01} max={1} nullable className={styles.number} />}
          </Field>
        </div>
      )}
      {problem && <p className={styles.failed}>{problem}</p>}
      <div className={styles.row}>
        <Field label="Servo goes to each side by">
          {(id) => (
            <NumberField
              id={id} value={notes.by} meta={{ unit: "deg" }} integer min={1} max={Math.max(1, Math.floor(Math.min(center - board.low, board.high - center)))} className={styles.number}
              onChange={(by) => by && change({ by, one: null, other: null, distance: null })}
            />
          )}
        </Field>
        {better !== null && better >= notes.by * 1.25 && (
          <Button size="sm" onClick={() => change({ by: better, one: null, other: null, distance: null })}>
            Measure again with {better}°, which is more exact
          </Button>
        )}
      </div>
      <Outcome label="Servo degrees for one degree of the nozzle" value={ratio.toFixed(2)} note={origin(own.ratio !== undefined, board.saved)}>
        {judged?.doubt ?? (kind === "xy" ? "3 to 6 is usual." : "")}
      </Outcome>
    </StepView>
  );
}

const MILLIMETERS = { unit: "m", display_unit: "mm", display_scale: 1000 };

const Row = ({ button, children }: { button: React.ReactNode; children: React.ReactNode }) => (
  <>
    {button}
    {children}
  </>
);

function Reading({ name, value, onChange }: { name: string; value: number | null; onChange: (value: number | null) => void }) {
  return (
    <span className={styles.reading}>
      <NumberField value={value} onChange={onChange} meta={{ unit: "deg" }} min={-180} max={180} nullable aria-label={`The gauge shows, ${name.toLowerCase()}`} className={styles.number} />
      <span className="dim">{name}</span>
    </span>
  );
}

function judge({ method, by, straight, one, other, distance, length }: TravelNotes) {
  if (method === "ruler") return distance !== null && length ? judgeTravel(by, fromRuler(distance, length)) : null;
  return one !== null && other !== null ? judgeTravel(by, fromGauge(straight, one, other)) : null;
}

const ENDS = [
  { key: "low", name: "Lower limit" },
  { key: "high", name: "Upper limit" },
] as const;

export function Limits({ session, servo }: ServoStepProps) {
  const { servos, numbers, draft, kind } = session;
  const own = numbers[servo];
  const { limit } = servos.mount;
  const now = servos.angle[servo];
  const proposed = proposedLimits(own.center, own.ratio, limit, servos.storable ? WHOLE : RELEASED_FIRMWARE);
  const room = nozzleRoom(own);
  const refusal = useRefusal("servo_hold");
  return (
    <StepView
      way={session} title="Set how far the servo may go"
      drawing={<SideView label="The nozzle must not touch the body tube" nozzles={[{ angle: -limit, as: "ghost" }, { angle: limit, as: "goal" }]} right={rightOf(session, servo)} clearance />}
      sight={<SimSide along={alongOf(session, servo)} />}
      next={{
        label: "Use these limits", unless: own.low < own.center && own.center < own.high ? null : "The center has to lie between the limits.",
        before: () => session.changeServo(servo, { low: own.low, high: own.high }),
      }}
    >
      <Words>
        {servos.storable ? (
          <p>
            With the proposed limits the nozzle can go {limit}° to both sides, and the servo has 2° to spare. In flight the servo never passes them.
            {kind === "polar" && " Toward the tilt servo, its arm touches the body tube at about 5.7°."}
          </p>
        ) : (
          <p>The proposed limits let the nozzle go {limit}° to both sides, as far as this firmware can: it moves the servo only between 60° and 120°. They hold for tests from here, not in flight.</p>
        )}
        <p>Drive to both ends in small steps and look at the circles. If anything touches, or the servo hums, go back a little and press "Set here".</p>
      </Words>
      <ServoControl servos={servos} servo={servo} label={SERVO_NAMES[kind][servo]} positions={[{ label: "Center", value: own.center }]} needs={[own.low, own.high]} />
      <div className={styles.ends}>
        <div>
          <ServoDial low={own.low} high={own.high} center={own.center} now={now} label="The way of the servo and its limits" />
        </div>
        <div className={styles.endRows}>
          {ENDS.map(({ key, name }, i) => (
            <div key={key} className={styles.end}>
              <span className="section">{name}</span>
              <span className={cx("num", styles.result)}>{show(own[key], "servo")}</span>
              <span className="dim">{room[i]! >= limit - 0.05 ? `Leaves the nozzle its ${limit}°` : `The nozzle only gets ${show(room[i]!, "angle")} far`}</span>
              <span className={styles.row}>
                <Button
                  size="sm" disabled={refusal !== null || now === null || (key === "low" ? now >= own.center - 1 : now <= own.center + 1) || Math.abs(now - own[key]) < 0.05}
                  onClick={() => session.changeServo(servo, { [key]: now! })}
                >
                  Set here{now !== null && `: ${show(now, "servo")}`}
                </Button>
                {(draft[servo][key] ?? proposed[i]) !== proposed[i] && (
                  <Button size="sm" variant="quiet" onClick={() => session.changeServo(servo, { [key]: undefined })}>
                    Back to {show(proposed[i]!, "servo")}
                  </Button>
                )}
              </span>
            </div>
          ))}
        </div>
      </div>
    </StepView>
  );
}
