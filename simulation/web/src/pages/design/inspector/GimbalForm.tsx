import { useEffect, useRef, type KeyboardEvent, type PointerEvent } from "react";
import type { Gimbal, MotorMount, PolarMount, VehicleSpec } from "../../../api/specs";
import type { Analysis, FieldError, JsonSchema } from "../../../api/types";
import { modelShape, newValue, SchemaForm } from "../../../form";
import { formatFixed, formatNumber } from "../../../lib/format";
import { Button, Notice, Segmented, StatusDot } from "../../../ui";
import { useDesign } from "../design";
import styles from "../design.module.css";
import { clearanceOf } from "../gimbal";
import { verdict } from "../steering";
import { editAt } from "./fields";

const LEAD = ["pivot", "limit_deg"];
const OMIT = ["mount"];
const MOUNTS = [
  { value: "xy", label: "X/Y", hint: "One servo tilts the motor toward x, the other toward y" },
  { value: "polar", label: "Polar", hint: "One servo turns the mount, the other tilts the motor in it to both sides" },
] as const;
const LABELS = { "Gimbal.pivot": "Pivot station", "Gimbal.limit_deg": "Deflection limit", "Gimbal.model": "Servo model", "Gimbal.rate_limit_deg_s": "Slew limit", "Gimbal.accel_limit_deg_s2": "Acceleration limit" };
/** Of a polar mount the servo of the gimbal is the one that tilts. */
const TILT_LABELS = { ...LABELS, "Gimbal.limit_deg": "Tilt limit, each way", "Gimbal.rate_limit_deg_s": "Tilt slew limit" };
const TURN_LEAD = ["range_deg", "rate_limit_deg_s", "time_constant"];
const TURN_LABELS = {
  "PolarMount.range_deg": "Rotation range", "PolarMount.rate_limit_deg_s": "Rotation speed", "PolarMount.time_constant": "Rotation time constant", "PolarMount.hold_deg": "Hold still below",
  "PolarMount.overrun_deg": "Wait at a stop for",
};

interface GimbalFormProps {
  schema: JsonSchema;
  spec: VehicleSpec;
  /** Of the motor mount. */
  mountPath: string;
  mount: MotorMount;
  analysis: Analysis | null;
  errors: readonly FieldError[];
  onShowSteering: () => void;
}

/** Thrust vectoring: whether it suffices, how it looks deflected, and its servos. */
export function GimbalForm({ schema, spec, mountPath, mount, analysis, errors, onShowSteering }: GimbalFormProps) {
  const path = `${mountPath}.gimbal`;
  const gimbal = mount.gimbal!;
  const steering = analysis?.steering;
  const result = steering && verdict(steering);
  const polar = gimbal.mount?.type === "polar" ? gimbal.mount : null;
  return (
    <>
      {result && (
        <div className={styles.verdict}>
          <StatusDot tone={result.tone}>
            <strong>{result.title}</strong>
          </StatusDot>
          <p>{[result.figures, result.advice].filter(Boolean).join(" ")}</p>
          <Button size="sm" onClick={onShowSteering}>
            Show over airspeed
          </Button>
        </div>
      )}
      <div className={styles.mountKind}>
        <h4 className="section">Mount</h4>
        <Segmented label="Mount" options={MOUNTS} value={polar ? "polar" : "xy"} onChange={(type) => type !== (polar ? "polar" : "xy") && editAt(path, withMount(gimbal, schema, type), "mount")} />
      </div>
      {polar && <Notice tone="warn">{turnNote(polar)}</Notice>}
      <Deflection limit={gimbal.limit_deg} round={polar !== null} />
      {analysis && <ClearanceNote spec={spec} mountPath={mountPath} mount={mount} analysis={analysis} />}
      {polar && (
        <>
          <h4 className="section">Rotation servo</h4>
          <SchemaForm key={`${path}.mount`} schema={schema} model="PolarMount" at={`${path}.mount`} value={polar} errors={errors} lead={TURN_LEAD} labels={TURN_LABELS} onChange={(next, field) => editAt(`${path}.mount`, next, field)} />
          <h4 className="section">Pivot and tilt servo</h4>
        </>
      )}
      <SchemaForm key={path} schema={schema} model="Gimbal" at={path} value={gimbal} errors={errors} omit={OMIT} lead={LEAD} labels={polar ? TILT_LABELS : LABELS} onChange={(next, field) => editAt(path, next, field)} />
    </>
  );
}

/** What a polar mount costs, which the numbers above, about forces only, do not show. */
function turnNote({ range_deg: [low, high], rate_limit_deg_s: rate }: PolarMount): string {
  const gap = low === null || high === null ? 0 : 180 - (high - low);
  const quarter = rate ? ` At ${formatNumber(rate)}°/s, a quarter turn takes ${formatNumber(90 / rate, 2)} s, and until then only part of the push is there.` : "";
  const missing = gap > 0.5 ? ` ${formatNumber(gap, 3)}° of directions are out of reach, on both sides.` : "";
  return `The mount has to turn before it can push another way.${quarter}${missing} The balance above leaves that out, so fly it with wind to find out whether it is quick enough.`;
}

function ClearanceNote({ spec, mountPath, mount, analysis }: { spec: VehicleSpec; mountPath: string; mount: MotorMount; analysis: Analysis }) {
  const clearance = clearanceOf(spec, mountPath, mount, analysis);
  if (!clearance) return null;
  const { nozzle, front, gap, touches } = clearance;
  const polar = mount.gimbal?.mount?.type === "polar";
  if (touches !== null) return <Notice tone="warn">The motor touches the airframe at {formatNumber(touches, 2)}° {polar ? "of tilt" : "on both axes"}, before the limit.</Notice>;
  return (
    <p className={styles.hint}>
      At full deflection the nozzle moves <span className="num">{formatNumber(nozzle * 1000, 2)} mm</span> and the front of the motor <span className="num">{formatNumber(front * 1000, 2)} mm</span>
      {gap !== null && (
        <>
          . {polar ? "There" : "With both axes at the limit"} it stays <span className="num">{formatNumber(gap * 1000, 2)} mm</span> clear of the airframe
        </>
      )}
      .
    </p>
  );
}

/** The gimbal on the other kind of mount. A limit that nobody has changed becomes the usual one of that kind. */
function withMount(gimbal: Gimbal, schema: JsonSchema, type: "xy" | "polar"): Gimbal {
  const [usual, next] = type === "polar" ? [5, 8] : [8, 5];
  return { ...gimbal, mount: newValue(modelShape(schema, type === "polar" ? "PolarMount" : "CrossMount")) as Gimbal["mount"], limit_deg: gimbal.limit_deg === usual ? next : gimbal.limit_deg };
}

/** Size of the pad in its own units; the limits are at +-50. */
const REACH = 62;

/** Tilts the nozzle on the model while somebody plays with it. */
function Deflection({ limit, round }: { limit: number; round: boolean }) {
  const shown = useDesign((s) => s.deflection);
  const pad = useRef<SVGSVGElement>(null);
  const [x, y] = shown ?? [0, 0];
  useEffect(() => () => useDesign.setState({ deflection: null }), []);

  const clamp = (v: number) => Math.min(limit, Math.max(-limit, v));
  const set = (dx: number, dy: number) => {
    const back = round ? Math.min(1, limit / Math.max(Math.hypot(dx, dy), 1e-9)) : 1;
    useDesign.setState({ deflection: [clamp(back * dx), clamp(back * dy)] });
  };
  const follow = (event: PointerEvent) => {
    const box = pad.current!.getBoundingClientRect();
    const at = (v: number, start: number, size: number) => (((v - start) / size) * 2 - 1) * (REACH / 50) * limit;
    set(at(event.clientX, box.left, box.width), -at(event.clientY, box.top, box.height));
  };
  const onKeyDown = (event: KeyboardEvent) => {
    const step = limit / (event.shiftKey ? 2 : 10);
    const move = { ArrowRight: [step, 0], ArrowLeft: [-step, 0], ArrowUp: [0, step], ArrowDown: [0, -step], Home: [-x, -y] }[event.key];
    if (!move) return;
    event.preventDefault();
    set(x + move[0]!, y + move[1]!);
  };
  return (
    <div className={styles.deflection}>
      <svg
        ref={pad}
        viewBox={`${-REACH} ${-REACH} ${2 * REACH} ${2 * REACH}`}
        role="slider"
        tabIndex={0}
        aria-label="Deflection of the thrust"
        aria-valuemin={0}
        aria-valuemax={limit}
        aria-valuenow={Math.hypot(x, y)}
        aria-valuetext={`x ${formatFixed(x, 1)} degrees, y ${formatFixed(y, 1)} degrees`}
        onPointerDown={(event) => {
          event.currentTarget.setPointerCapture(event.pointerId);
          follow(event);
        }}
        onPointerMove={(event) => event.currentTarget.hasPointerCapture(event.pointerId) && follow(event)}
        onKeyDown={onKeyDown}
      >
        {round ? <circle r={50} className={styles.padLimit} /> : <rect x={-50} y={-50} width={100} height={100} rx={3} className={styles.padLimit} />}
        <path d="M-50 0H50M0-50V50" className={styles.padAxes} />
        <line x1={0} y1={0} x2={(50 * x) / limit} y2={(-50 * y) / limit} className={styles.padThrust} />
        <circle cx={(50 * x) / limit} cy={(-50 * y) / limit} r={5} className={styles.padDot} data-active={shown !== null || undefined} />
      </svg>
      <div>
        <h4 className="section">Try a deflection</h4>
        <p className="num">
          x {formatFixed(x, 1)}°, y {formatFixed(y, 1)}°
        </p>
        <p className={styles.hint}>Drag, or use the arrow keys. It shows where the thrust points, seen from the nose.</p>
        {shown && (
          <Button size="sm" variant="quiet" onClick={() => useDesign.setState({ deflection: null })}>
            Show the whole
          </Button>
        )}
      </div>
    </div>
  );
}
