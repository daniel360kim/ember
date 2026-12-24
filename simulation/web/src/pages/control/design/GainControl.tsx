import { createContext, useContext } from "react";
import type { WidgetProps } from "../../../form";
import { humanize } from "../../../lib/format";
import { NumberField, Slider } from "../../../ui";
import styles from "../control.module.css";
import { placeOf, trackOf, valueAt } from "./gain";

/** Values the sliders are centred on, by field. */
export const UsualValues = createContext<Record<string, unknown>>({});

/** A number to type or to drag. The slider goes by ratio around the value that the design started from, which has a mark. */
export function GainControl({ value, onChange, shape, path, id, invalid }: WidgetProps<number | null>) {
  const name = String(path.at(-1));
  const usual = useContext(UsualValues)[name];
  if (shape.kind !== "number") return null;
  const start = typeof usual === "number" ? usual : (value ?? 0);
  const track = trackOf(start, value ?? NaN, shape.range);
  return (
    <div className={styles.gain}>
      <NumberField id={id} size="sm" value={value} onChange={onChange} meta={shape.meta} {...shape.range} digits={3} invalid={invalid} />
      {track && (
        <Slider
          label={`${humanize(name)}, slider`} min={0} max={1} step={0.005} value={placeOf(value!, track)} valueText={String(value)}
          marks={[{ value: placeOf(start, track), label: `Started from ${start}` }]} onChange={(place) => onChange(valueAt(place, track))}
        />
      )}
    </div>
  );
}
