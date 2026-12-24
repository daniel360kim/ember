import type { UnitMeta } from "../../../lib/units";
import { Field, NumberField, StatusDot, tip } from "../../../ui";
import styles from "../control.module.css";
import { usePage } from "../page";
import type { Kick } from "./kick";

interface KickBarProps {
  kick: Kick;
  /** A flight with these settings is being computed. */
  flying: boolean;
  /** There is a controller on screen that only flies when somebody asks for it. */
  slow: boolean;
  /** Burnout, s; null while that is not known. */
  end: number | null;
}

const FIELDS: { name: keyof Kick; label: string; unit: UnitMeta; most: number; hint: string }[] = [
  { name: "tiltDeg", label: "Starts tilted by", unit: { unit: "deg" }, most: 30, hint: "Downwind, as it stands on the pad" },
  { name: "gust", label: "Gust", unit: { unit: "m/s" }, most: 30, hint: "Largest speed of a side wind that comes and goes within 10 m of height" },
  { name: "gustTime", label: "Gust after", unit: { unit: "s" }, most: 60, hint: "Seconds after ignition" },
  { name: "wind", label: "Steady wind", unit: { unit: "m/s" }, most: 30, hint: "Two metres above the ground; it grows with height" },
  { name: "turbulence", label: "Turbulence", unit: { unit: "", display_unit: "%", display_scale: 100 }, most: 1, hint: "How much the steady wind varies. 10 to 20 % are usual over open ground." },
];

/** What the controllers are put to. */
export function KickBar({ kick, flying, slow, end }: KickBarProps) {
  return (
    <div className={styles.kick}>
      {FIELDS.map(({ name, label, unit, most, hint }) => (
        <Field key={name} label={label}>
          {(id) => (
            <span {...tip(hint)}>
              <NumberField id={id} size="sm" value={kick[name]} meta={unit} min={0} max={name === "gustTime" ? (end ?? most) : most} onChange={(value) => value !== null && usePage.setState({ kick: { ...kick, [name]: value } })} />
            </span>
          )}
        </Field>
      ))}
      <p className={styles.kickState}>
        {flying ? (
          <StatusDot tone="accent" pulse>
            Flying
          </StatusDot>
        ) : (
          !slow && <span className="dim">Flown again with every change</span>
        )}
      </p>
    </div>
  );
}
