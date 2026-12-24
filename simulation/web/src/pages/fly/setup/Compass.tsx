import { useRef, type PointerEvent } from "react";
import { azimuthOf, compassPoint } from "../../../domain/weather";
import type { WidgetProps } from "../../../form";
import { NumberField } from "../../../ui";
import styles from "../fly.module.css";

const DEGREES = { unit: "deg" };
/** Dragging the needle goes by this many degrees. */
const STEP = 5;

/** A compass direction: a number, its name, and a needle to turn. `inwards` for wind, which is named after where it comes from. */
function Compass({ value, onChange, id, invalid, inwards }: WidgetProps<number> & { inwards: boolean }) {
  const dial = useRef<SVGSVGElement>(null);
  const follow = (event: PointerEvent) => {
    const box = dial.current!.getBoundingClientRect();
    const azimuth = azimuthOf(event.clientX - box.left - box.width / 2, box.top + box.height / 2 - event.clientY);
    onChange((Math.round(azimuth / STEP) * STEP) % 360);
  };
  return (
    <div className={styles.compass}>
      {/* The field next to it does the same with the keyboard. */}
      <svg
        ref={dial}
        viewBox="-22 -22 44 44"
        aria-hidden
        onPointerDown={(event) => {
          event.currentTarget.setPointerCapture(event.pointerId);
          follow(event);
        }}
        onPointerMove={(event) => event.currentTarget.hasPointerCapture(event.pointerId) && follow(event)}
      >
        <circle r={20} className={styles.dial} />
        <path d="M0-20V-16M20 0H16M0 20V16M-20 0H-16" className={styles.dialTicks} />
        <g transform={`rotate(${value})`} className={styles.needle}>
          <path d={inwards ? "M0-18V6" : "M0 12V-14"} />
          <path d={inwards ? "M-4 2L0 9L4 2Z" : "M-4-10L0-17L4-10Z"} data-head />
        </g>
      </svg>
      <NumberField id={id} value={value} meta={DEGREES} invalid={invalid} onChange={(v) => v !== null && onChange(((v % 360) + 360) % 360)} />
      <span className={styles.point}>{compassPoint(value)}</span>
    </div>
  );
}

export const FromControl = (props: WidgetProps<number>) => <Compass {...props} inwards />;
export const TowardsControl = (props: WidgetProps<number>) => <Compass {...props} inwards={false} />;
