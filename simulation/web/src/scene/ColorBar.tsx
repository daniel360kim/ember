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
  /** Lies on its side, for where there is little room. Its last value carries the unit. */
  flat?: boolean;
  className?: string;
}

/** Legend of a colour scale. Position it with `className` or a wrapper. */
export function ColorBar({ scale, label, unit = {}, note, flat, className }: ColorBarProps) {
  const { unit: name, scale: factor } = displayUnit(unit);
  const ticks = (flat ? [0, 1] : [1, 0.75, 0.5, 0.25, 0]).map((t) => scale.min + t * (scale.max - scale.min));
  const heading = [label, !flat && unitLabel(name)].filter(Boolean).join(" ");
  return (
    <div className={cx(styles.colorBar, flat && styles.flat, className)}>
      {heading && <h3>{heading}</h3>}
      {note && <p>{note}</p>}
      <span className={styles.ramp} style={{ background: colormap(scale.map).gradient(flat ? "to right" : "to top") }} />
      <ol className="num">
        {ticks.map((value, i) => (
          <li key={i}>
            {formatNumber(value * factor, 3)}
            {flat && i === ticks.length - 1 && ` ${unitLabel(name)}`}
          </li>
        ))}
      </ol>
    </div>
  );
}
