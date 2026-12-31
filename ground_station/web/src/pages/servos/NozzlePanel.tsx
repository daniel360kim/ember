import { useState, type ReactNode } from "react";
import { ArrowRightIcon, CalibrateIcon, IconButton, Panel, Segmented, type Icon } from "@studio/ui";
import { NozzlePad } from "@/domain/NozzlePad";
import { StepField } from "@/domain/StepField";
import { jog, ResultText, useBoard, useCommand, useSim } from "@/live";
import { asAsked, directionOf, gimbalTowards, mountAngle, RAD, tiltOf } from "./angles";
import { useInTurn, useServos } from "./hooks";
import styles from "./servos.module.css";

/** Below this the direction of the nozzle is noise, deg. The rotation servo of a polar mount does not turn for less either. */
const STRAIGHT = 0.25;

/** The places at the limit, laid out like the pad: direction of the end of the nozzle from +X towards +Y, or null for the middle. */
const PLACES: { name: string; direction: number | null }[] = [
  { name: "−X and +Y", direction: 135 }, { name: "+Y", direction: 90 }, { name: "+X and +Y", direction: 45 },
  { name: "−X", direction: 180 }, { name: "Center", direction: null }, { name: "+X", direction: 0 },
  { name: "−X and −Y", direction: -135 }, { name: "−Y", direction: -90 }, { name: "+X and −Y", direction: -45 },
];
const DiagonalIcon = (turn: number): Icon => (props) => <ArrowRightIcon {...props} style={{ transform: `rotate(${-turn}deg)` }} />;
const ICONS = new Map(PLACES.map(({ direction }) => [direction, direction === null ? CalibrateIcon : DiagonalIcon(direction)]));

/** What the board says of an angle differs by this much from what it was told, deg. */
const ROUNDING = 0.03;

interface Asked {
  x: number;
  y: number;
  /** Cannot be read from a nozzle that stands straight, so it is kept. */
  direction: number;
  tilt: number;
}

/** The nozzle as a whole: by dragging, with exact angles, and to the places that are worth a look. The picture stays, what is below it scrolls. */
export function NozzlePanel({ children }: { children: ReactNode }) {
  const { mount, j6, held, angle, steering, storable } = useServos();
  const gimbal = useBoard((b) => b.gimbal);
  const lean = useBoard((b) => b.lean);
  const sim = useSim();
  const move = useCommand("jog");
  const polar = mount.kind === "polar";
  const [form, setForm] = useState<"xy" | "polar">("xy");
  const [asked, setAsked] = useState<Asked | null>(null);
  const send = useInTurn(([x, y]: [number, number]) => move.run({ x, y }));
  const to = (x: number, y: number) => {
    setAsked({ x, y, direction: tiltOf([x, y]) > STRAIGHT ? directionOf([x, y]) : (asked?.direction ?? 0), tilt: tiltOf([x, y]) });
    send([x, y]);
  };
  const towards = (direction: number, tilt: number) => {
    const [x, y] = gimbalTowards(direction, tilt);
    setAsked({ x, y, direction, tilt });
    send([x, y]);
  };

  const x = asAsked(gimbal && gimbal[0], asked && asked.x, ROUNDING);
  const y = asAsked(gimbal && gimbal[1], asked && asked.y, ROUNDING);
  const tilt = asAsked(gimbal && tiltOf(gimbal), asked && asked.tilt, ROUNDING);
  const straight = tilt === null || tilt <= STRAIGHT;
  // A little to the side is a large angle while the tilt is small.
  const direction = straight ? (asked?.direction ?? 0) : asAsked(directionOf(gimbal!), asked && asked.direction, ROUNDING / tilt / RAD);
  const disabled = move.refusal ?? (steering ? "The steering check is running" : null);
  const place = (at: number | null) => {
    if (at === null) return to(0, 0);
    const [px, py] = gimbalTowards(at, mount.limit);
    // The corners of a square lie further out than its sides.
    if (!polar && at % 90 !== 0) return to(Math.sign(px) * mount.limit, Math.sign(py) * mount.limit);
    towards(at, mount.limit);
  };
  /** How far one axis may go while the other one stays: less near the edge of a circle. */
  const room = (other: number | null) => (polar && other !== null ? Math.floor(100 * Math.sqrt(Math.max(0, mount.limit ** 2 - other ** 2))) / 100 : mount.limit);
  const common = { disabled, steps: [1, 0.1] as const, bare: true, className: styles.field };
  const heldNames = (["j6", "j7"] as const).filter((servo) => held[servo]).map((servo) => servo.toUpperCase());

  return (
    <>
      <Panel title="Nozzle" meta={polar ? `up to ${mount.limit}° in every direction` : `up to ${mount.limit}° on each axis`} className={styles.picture}>
        <div className={styles.padRow}>
          <NozzlePad
            command={gimbal} lean={lean} real={sim?.nozzle} limit={mount.limit} round={polar} range={mount.range} plane={polar && angle.j6 !== null ? mountAngle(j6, angle.j6) : null} reading="legend"
            onDrag={jog} onDrop={to} disabled={disabled} className={styles.pad}
          />
          <div className={styles.places} role="group" aria-label="To the limit">
            {PLACES.map(({ name, direction: at }) => (
              <IconButton key={name} icon={ICONS.get(at)!} label={at === null ? "Center" : `End of the nozzle to ${name}, at the limit`} variant="default" disabled={disabled !== null} onClick={() => place(at)} />
            ))}
          </div>
        </div>
      </Panel>
      <div className={styles.below}>
        <div className={styles.nozzle}>
          {polar && (
            <Segmented label="Type the nozzle angle as" size="sm" value={form} onChange={setForm} options={[{ value: "xy", label: "x and y" }, { value: "polar", label: "Direction and tilt" }]} />
          )}
          <div className={styles.fields}>
            {polar && form === "polar" ? (
              <>
                <StepField {...common} label="Direction" value={round(direction, 1)} min={-180} max={180} steps={[15, 1]} onChange={(d) => towards(d, straight ? 0 : tilt)} />
                <StepField {...common} label="Tilt" value={round(tilt, 2)} min={0} max={mount.limit} onChange={(t) => towards(direction!, t)} />
              </>
            ) : (
              <>
                <StepField {...common} label="x" value={x} min={-room(y)} max={room(y)} onChange={(v) => to(v, y ?? 0)} />
                <StepField {...common} label="y" value={y} min={-room(x)} max={room(x)} onChange={(v) => to(x ?? 0, v)} />
              </>
            )}
          </div>
          <p className={styles.outcome} role="status">
            {move.result?.ok === false ? (
              <ResultText result={move.result} />
            ) : disabled !== null ? (
              disabled
            ) : heldNames.length > 0 ? (
              `${heldNames.join(" and ")} ${heldNames.length > 1 ? "are" : "is"} held by hand. Moving the nozzle ends that.`
            ) : !storable ? (
              "In whole servo degrees the nozzle moves in steps of 0.2°."
            ) : (
              polar && form === "polar" && "The direction counts from +X towards +Y."
            )}
          </p>
        </div>
        {children}
      </div>
    </>
  );
}

const round = (value: number | null, decimals: number): number | null => (value === null ? null : Number(value.toFixed(decimals)) || 0);
