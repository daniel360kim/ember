import { useRef, type CSSProperties, type KeyboardEvent, type PointerEvent } from "react";
import styles from "./slider.module.css";
import { tip } from "./Tooltip";

interface SliderProps {
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
  label: string;
  /** Spoken value, with its unit. */
  valueText?: string;
  /** Points of interest along the track. */
  marks?: { value: number; label: string }[];
}

export function Slider({ value, min, max, step, onChange, label, valueText, marks }: SliderProps) {
  const track = useRef<HTMLDivElement>(null);
  const span = max - min || 1;
  const fraction = (v: number) => Math.min(Math.max((v - min) / span, 0), 1);
  const set = (v: number) => onChange(Math.min(max, Math.max(min, min + Math.round((v - min) / step) * step)));

  const follow = (event: PointerEvent) => {
    const box = track.current!.getBoundingClientRect();
    set(min + ((event.clientX - box.left) / box.width) * span);
  };
  const onKeyDown = (event: KeyboardEvent) => {
    const page = Math.max(step, span / 10);
    const next = {
      ArrowRight: value + step, ArrowUp: value + step, ArrowLeft: value - step, ArrowDown: value - step,
      PageUp: value + page, PageDown: value - page, Home: min, End: max,
    }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    set(next);
  };
  return (
    <div
      role="slider"
      tabIndex={0}
      aria-label={label}
      aria-valuemin={min}
      aria-valuemax={max}
      aria-valuenow={value}
      aria-valuetext={valueText}
      className={styles.slider}
      style={{ "--fraction": fraction(value) } as CSSProperties}
      onPointerDown={(event) => {
        event.currentTarget.setPointerCapture(event.pointerId);
        follow(event);
      }}
      onPointerMove={(event) => event.currentTarget.hasPointerCapture(event.pointerId) && follow(event)}
      onKeyDown={onKeyDown}
    >
      <div ref={track} className={styles.track}>
        <div className={styles.fill} />
        {marks?.map((mark, i) => (
          <span key={i} className={styles.mark} style={{ left: `${fraction(mark.value) * 100}%` }} {...tip(mark.label)} />
        ))}
        <span className={styles.thumb} />
      </div>
    </div>
  );
}
