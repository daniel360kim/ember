import { useEffect, useRef, type KeyboardEvent, type PointerEvent } from "react";
import type { MotorMount, VehicleSpec } from "../../../api/specs";
import type { Analysis, FieldError, JsonSchema } from "../../../api/types";
import { SchemaForm } from "../../../form";
import { formatFixed, formatNumber } from "../../../lib/format";
import { Button, Notice, StatusDot } from "../../../ui";
import { useDesign } from "../design";
import styles from "../design.module.css";
import { clearanceOf } from "../gimbal";
import { verdict } from "../steering";
import { editAt } from "./fields";

const LEAD = ["pivot", "limit_deg"];
const LABELS = { "Gimbal.pivot": "Pivot station", "Gimbal.limit_deg": "Deflection limit", "Gimbal.model": "Servo model", "Gimbal.rate_limit_deg_s": "Slew limit", "Gimbal.accel_limit_deg_s2": "Acceleration limit" };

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
      <Deflection limit={gimbal.limit_deg} />
      {analysis && <ClearanceNote spec={spec} mountPath={mountPath} mount={mount} analysis={analysis} />}
      <SchemaForm key={path} schema={schema} model="Gimbal" at={path} value={gimbal} errors={errors} lead={LEAD} labels={LABELS} onChange={(next, field) => editAt(path, next, field)} />
    </>
  );
}

function ClearanceNote({ spec, mountPath, mount, analysis }: { spec: VehicleSpec; mountPath: string; mount: MotorMount; analysis: Analysis }) {
  const clearance = clearanceOf(spec, mountPath, mount, analysis);
  if (!clearance) return null;
  const { nozzle, front, gap, touches } = clearance;
  if (touches !== null) return <Notice tone="warn">The motor touches the airframe at {formatNumber(touches, 2)}° on both axes, before the limit.</Notice>;
  return (
    <p className={styles.hint}>
      At full deflection the nozzle moves <span className="num">{formatNumber(nozzle * 1000, 2)} mm</span> and the front of the motor <span className="num">{formatNumber(front * 1000, 2)} mm</span>
      {gap !== null && (
        <>
          . With both axes at the limit it stays <span className="num">{formatNumber(gap * 1000, 2)} mm</span> clear of the airframe
        </>
      )}
      .
    </p>
  );
}

/** Size of the pad in its own units; the limits are at +-50. */
const REACH = 62;

/** Tilts the nozzle on the model while somebody plays with it. */
function Deflection({ limit }: { limit: number }) {
  const shown = useDesign((s) => s.deflection);
  const pad = useRef<SVGSVGElement>(null);
  const [x, y] = shown ?? [0, 0];
  useEffect(() => () => useDesign.setState({ deflection: null }), []);

  const clamp = (v: number) => Math.min(limit, Math.max(-limit, v));
  const set = (dx: number, dy: number) => useDesign.setState({ deflection: [clamp(dx), clamp(dy)] });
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
        <rect x={-50} y={-50} width={100} height={100} rx={3} className={styles.padLimit} />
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
