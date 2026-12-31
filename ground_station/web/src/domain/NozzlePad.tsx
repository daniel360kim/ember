import { useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { cx } from "@studio/lib/dom";
import { tip } from "@studio/ui";
import { digits } from "./format";
import styles from "./nozzlepad.module.css";

/** Half the width of the pad in its own units, and that of the square or circle of the limits. */
const HALF = 120;
const SQUARE = 96;

type Pair = readonly [number, number];

/** Where the end of the nozzle is drawn for a `gimbal` [x, y]: x to the right, body +Y up, and the nozzle at [x, -y]. In units of the limit, y down as on a screen. */
export const nozzleOnPad = ([x, y]: Pair, limit: number): [number, number] => [x / limit, y / limit];

/** The `gimbal` that puts the end of the nozzle at a point of the pad, inside the square of an X/Y mount or the circle of a polar one. */
export function gimbalFromPad([px, py]: Pair, limit: number, round = false): [number, number] {
  const inside = (v: number) => Math.min(Math.max(v, -1), 1);
  const over = round ? Math.max(1, Math.hypot(px, py)) : 1;
  // Towards the middle, so that it does not end up outside by rounding.
  const angle = (v: number) => Math.trunc((round ? v / over : inside(v)) * limit * 100 + Math.sign(v) * 1e-6) / 100 || 0;
  return [angle(px), angle(py)];
}

/** Where a lean is drawn on the same scale. The nose at [x, y] in body axes, so y points the other way than for `gimbal`. */
export const leanOnPad = ([x, y]: Pair, limit: number): [number, number] => [x / limit, -y / limit];

/** Outline of the directions, from one angle to another, deg from body +X towards +Y, in which a polar mount does not reach the nozzle's place exactly. */
function wedge(from: number, to: number): string {
  const [x, y] = [from, to].map((deg) => (deg * Math.PI) / 180).map((r) => `${SQUARE * Math.cos(r)} ${-SQUARE * Math.sin(r)}`);
  return `M0 0L${x}A${SQUARE} ${SQUARE} 0 0 0 ${y}Z`;
}

/** Brings a point back to the edge of the pad, in its direction. `outside` says that it lies further out. */
function onto([px, py]: Pair): { x: number; y: number; outside: boolean } {
  const over = Math.max(Math.abs(px), Math.abs(py)) / ((HALF - 9) / SQUARE);
  return over > 1 ? { x: (px / over) * SQUARE, y: (py / over) * SQUARE, outside: true } : { x: px * SQUARE, y: py * SQUARE, outside: false };
}

interface NozzlePadProps {
  /** Nozzle angle that the board commands, deg, with the signs of `gimbal`. Nothing measures the real one. */
  command: Pair | null;
  /** Where the nose leans to, deg. A nozzle that steers right stands on the other side of the middle. */
  lean?: Pair | null;
  /** Of a simulated board, where the nozzle really is. */
  real?: Pair | null;
  /** How far the nozzle goes, deg: on each axis, or in any direction with `round`. */
  limit?: number;
  /** The nozzle hangs in a polar mount, whose limit is a circle. */
  round?: boolean;
  /** Polar: the plane in which the nozzle tilts now, and the angles between which it can turn, deg from body +X towards +Y. */
  plane?: number | null;
  range?: Pair | null;
  /** Width in px; by default it fills its container. */
  size?: number;
  /** Shows the command in numbers, and what the marks mean; "legend" only the second. */
  reading?: boolean | "legend";
  /** Makes it draggable. Called while the pointer moves; give it `jog`. */
  onDrag?: (x: number, y: number) => void;
  /** The drag is over, or the pad was double clicked (0, 0), or a key was pressed: give it the command `jog`, which is acknowledged. */
  onDrop?: (x: number, y: number) => void;
  /** Why it cannot be dragged now. */
  disabled?: string | null;
  className?: string;
}

/**
 * The end of the nozzle seen from the nose, within the square or circle it can reach. The commanded nozzle, the lean of the rocket
 * and, with a simulated board, the real nozzle are drawn on the same scale.
 */
export function NozzlePad({ command, lean, real, limit = 5, round = false, plane = null, range = null, size, reading = false, onDrag, onDrop, disabled = null, className }: NozzlePadProps) {
  const pad = useRef<SVGSVGElement>(null);
  const [target, setTarget] = useState<[number, number] | null>(null);
  const draggable = Boolean(onDrag ?? onDrop) && disabled === null;

  const at = (event: PointerEvent): [number, number] => {
    const box = pad.current!.getBoundingClientRect();
    const unit = (box.width / (2 * HALF)) * SQUARE;
    return gimbalFromPad([(event.clientX - box.left - box.width / 2) / unit, (event.clientY - box.top - box.height / 2) / unit], limit, round);
  };
  const onPointerDown = (event: PointerEvent<SVGSVGElement>) => {
    if (!draggable || event.button !== 0) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    const next = at(event);
    setTarget(next);
    onDrag?.(...next);
  };
  const onPointerMove = (event: PointerEvent<SVGSVGElement>) => {
    if (!target) return;
    const next = at(event);
    setTarget(next);
    onDrag?.(...next);
  };
  const release = () => {
    if (!target) return;
    setTarget(null);
    onDrop?.(...target);
  };
  const onKeyDown = (event: KeyboardEvent) => {
    // Along the picture: up moves the end of the nozzle up, which is a negative y.
    const step = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
    if (!draggable || !step || !command) return;
    event.preventDefault();
    const by = event.shiftKey ? 1 : 0.1;
    onDrop?.(...gimbalFromPad([(command[0] + by * step[0]!) / limit, (command[1] + by * step[1]!) / limit], limit, round));
  };

  const nozzle = command && onto(nozzleOnPad(command, limit));
  const nose = lean && onto(leanOnPad(lean, limit));
  const truth = real && onto(nozzleOnPad(real, limit));
  const wanted = target && onto(nozzleOnPad(target, limit));
  const lines = Array.from({ length: Math.ceil(limit) - 1 }, (_, i) => ((i + 1) / limit) * SQUARE).flatMap((v) => [-v, v]);
  // Half a turn of the plane is every direction, because the nozzle tilts to both sides of it.
  const missing = range ? [0, 180].map((side) => [range[1] + side, range[0] + side + 180] as const).filter(([from, to]) => to - from > 0.5) : [];
  const say = command ? `Nozzle at ${digits(command[0], "nozzle")} and ${digits(command[1], "nozzle")} degrees` : "Nozzle";
  return (
    <figure className={cx(styles.pad, className)} style={size ? { width: size, flex: "none" } : undefined} {...tip(disabled ?? undefined)}>
      <svg
        ref={pad}
        viewBox={`${-HALF} ${-HALF} ${2 * HALF} ${2 * HALF}`}
        role="img"
        aria-label={say}
        className={cx(draggable && styles.draggable)}
        tabIndex={draggable ? 0 : undefined}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={release}
        onPointerCancel={release}
        onDoubleClick={() => draggable && onDrop?.(0, 0)}
        onKeyDown={onKeyDown}
      >
        {round ? <circle r={SQUARE} className={styles.limit} /> : <rect x={-SQUARE} y={-SQUARE} width={2 * SQUARE} height={2 * SQUARE} rx={3} className={styles.limit} />}
        {round ? (
          lines.filter((v) => v > 0).map((v) => <circle key={v} r={v} className={styles.grid} />)
        ) : (
          <path d={lines.map((v) => `M${v} ${-SQUARE}V${SQUARE}M${-SQUARE} ${v}H${SQUARE}`).join("")} className={styles.grid} />
        )}
        {missing.map(([from, to]) => (
          <path key={from} d={wedge(from, to)} className={styles.missing} />
        ))}
        <path d={`M${-SQUARE} 0H${SQUARE}M0 ${-SQUARE}V${SQUARE}`} className={styles.axes} />
        <g className="live-picture">
          {plane !== null && <path d={`M${-SQUARE} 0H${SQUARE}`} transform={`rotate(${-plane})`} className={styles.plane} />}
          {truth && <rect x={-6} y={-6} width={12} height={12} transform={`translate(${truth.x} ${truth.y}) rotate(45)`} className={styles.real} />}
          {nose && <circle cx={nose.x} cy={nose.y} r={9} className={styles.lean} data-outside={nose.outside || undefined} />}
          {nozzle && <path d={`M0 0L${nozzle.x} ${nozzle.y}`} className={styles.arm} />}
          {nozzle && <circle cx={nozzle.x} cy={nozzle.y} r={7} className={styles.nozzle} />}
        </g>
        <text x={SQUARE + 4} y={4}>
          +X
        </text>
        <text x={0} y={-SQUARE - 7} textAnchor="middle">
          +Y
        </text>
        <text x={SQUARE - 5} y={SQUARE - 6} textAnchor="end" className={styles.scale}>
          {round ? limit : `±${limit}`}°
        </text>
        {wanted && <circle cx={wanted.x} cy={wanted.y} r={12} className={styles.target} />}
      </svg>
      {reading && (
        <figcaption>
          {reading === true && (
            <span className={cx("num live", styles.numbers)}>
              x {digits(command?.[0], "nozzle").padStart(5)}°{"  "}y {digits(command?.[1], "nozzle").padStart(5)}°
            </span>
          )}
          <span className={styles.legend}>
            <span data-kind="nozzle">Nozzle</span>
            {lean !== undefined && <span data-kind="lean">Lean</span>}
            {plane !== null && <span data-kind="plane">Tilt plane</span>}
            {real && <span data-kind="real">Real nozzle</span>}
          </span>
        </figcaption>
      )}
    </figure>
  );
}
