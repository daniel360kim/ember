import { useRef, type KeyboardEvent, type PointerEvent } from "react";
import { cx } from "@studio/lib/dom";
import { digits } from "./format";
import { angleAt, leanToPoint, pointToLean, radiusOf } from "./lean";
import styles from "./level.module.css";

const RINGS = [5, 15, 45];
/** Radius of the rim in the units of the picture, and half its width. */
const RIM = 100;
const HALF = 116;
const DIAGONAL = Math.SQRT1_2;

interface LevelProps {
  /** Where the nose leans to, deg, in body axes. Null while it is not known. */
  lean: readonly [number, number] | null;
  /** Width in px; by default it fills its container. */
  size?: number;
  /** Shows the tilt in numbers below the picture. */
  reading?: boolean;
  label?: string;
  /** Lets somebody lean it by dragging. Double click stands it up. */
  onLean?: (lean: [number, number]) => void;
  className?: string;
}

/**
 * Which way and how far the nose leans, seen from above the nose. The dot is the nose; in the middle the rocket stands
 * upright. The rings are at 5°, 15° and 45°, the rim at 90°.
 */
export function Level({ lean, size, reading = false, label = "Lean of the rocket", onLean, className }: LevelProps) {
  const picture = useRef<SVGSVGElement>(null);
  const [x, y] = lean ? leanToPoint(lean) : [0, 0];
  const tilt = lean ? Math.hypot(lean[0], lean[1]) : null;
  /** Too small for the numbers of the rings; the names of the axes keep their size and go inside. */
  const small = size !== undefined && size < 200;

  const drag = (event: PointerEvent<SVGSVGElement>) => {
    if (!onLean || (event.type !== "pointerdown" && !event.currentTarget.hasPointerCapture(event.pointerId))) return;
    if (event.type === "pointerdown") event.currentTarget.setPointerCapture(event.pointerId);
    const box = picture.current!.getBoundingClientRect();
    const unit = box.width / (2 * HALF);
    const at: [number, number] = [(event.clientX - box.left - box.width / 2) / unit / RIM, -(event.clientY - box.top - box.height / 2) / unit / RIM];
    onLean(pointToLean(at).map((v) => Math.round(v * 10) / 10) as [number, number]);
  };
  const onKeyDown = (event: KeyboardEvent) => {
    const step = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[event.key];
    if (!onLean || !lean || !step) return;
    event.preventDefault();
    const by = event.shiftKey ? 5 : 1;
    const next = [lean[0] + by * step[0]!, lean[1] + by * step[1]!];
    if (Math.hypot(next[0]!, next[1]!) <= angleAt(1)) onLean(next as [number, number]);
  };

  return (
    <figure className={cx(styles.level, className)} style={size ? { width: size, flex: "none" } : undefined}>
      <svg
        ref={picture}
        viewBox={`${-HALF} ${-HALF} ${2 * HALF} ${2 * HALF}`}
        role="img"
        aria-label={tilt === null ? label : `${label}: ${digits(tilt, "angle")} degrees`}
        className={cx(onLean && styles.draggable)}
        tabIndex={onLean ? 0 : undefined}
        onPointerDown={drag}
        onPointerMove={drag}
        onDoubleClick={() => onLean?.([0, 0])}
        onKeyDown={onKeyDown}
      >
        <circle r={RIM} className={styles.face} />
        {RINGS.map((angle) => (
          <circle key={angle} r={RIM * radiusOf(angle)} className={styles.ring} />
        ))}
        <path d={`M${-RIM} 0H${RIM}M0 ${-RIM}V${RIM}`} className={styles.axes} />
        {!small &&
          RINGS.map((angle) => (
            <text key={angle} x={RIM * radiusOf(angle) * DIAGONAL} y={RIM * radiusOf(angle) * DIAGONAL} className={styles.scale}>
              {angle}°
            </text>
          ))}
        <text x={small ? RIM - 6 : RIM + 14} y={small ? -6 : -4} className={styles.axis} textAnchor="end" style={small ? { fontSize: (10.5 * 2 * HALF) / size } : undefined}>
          +X
        </text>
        <text x={small ? 6 : 0} y={small ? -RIM + 20 : -RIM - 4} className={styles.axis} textAnchor={small ? "start" : "middle"} style={small ? { fontSize: (10.5 * 2 * HALF) / size } : undefined}>
          +Y
        </text>
        {lean && (
          <g className="live-picture">
            <path d={`M0 0L${RIM * x} ${-RIM * y}`} className={styles.arm} />
            <circle cx={RIM * x} cy={-RIM * y} r={8} className={styles.nose} />
          </g>
        )}
      </svg>
      {reading && (
        <figcaption>
          <span className="section">Tilt</span>
          <span className={cx("num live", styles.tilt)}>{digits(tilt, "angle")}°</span>
        </figcaption>
      )}
    </figure>
  );
}
