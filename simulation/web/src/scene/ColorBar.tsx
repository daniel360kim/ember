import { colormap, type ColorScale } from "../lib/color";
import { formatNumber } from "../lib/format";
import { displayUnit, unitLabel, type UnitMeta } from "../lib/units";
import { cx } from "../lib/dom";
import styles from "./scene.module.css";

interface ColorBarProps {
  scale: ColorScale;
  label: string;
  unit?: UnitMeta;
  /** What else the picture says about this quantity: "white line: Mach 1". */
  note?: string;
  className?: string;
}

/** Legend of a colour scale. Position it with `className` or a wrapper. */
export function ColorBar({ scale, label, unit = {}, note, className }: ColorBarProps) {
  const { unit: name, scale: factor } = displayUnit(unit);
  const ticks = [1, 0.75, 0.5, 0.25, 0].map((t) => scale.min + t * (scale.max - scale.min));
  return (
    <div className={cx(styles.colorBar, className)}>
      <h3>
        {label} {unitLabel(name)}
      </h3>
      {note && <p>{note}</p>}
      <span className={styles.ramp} style={{ background: colormap(scale.map).gradient("to top") }} />
      <ol className="num">
        {ticks.map((value, i) => (
          <li key={i}>{formatNumber(value * factor, 3)}</li>
        ))}
      </ol>
    </div>
  );
}
