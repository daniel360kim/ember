import type { ParameterInfo } from "../../../api/types";
import { correctionText } from "../../../domain/parameters";
import type { UnitMeta } from "../../../lib/units";
import { useParameters } from "../../../state/catalog";
import { Field, NumberField, Select, StatusDot, tip } from "../../../ui";
import styles from "../control.module.css";
import { usePage } from "../page";
import type { Kick } from "./kick";
import type { Calibrated } from "./rocket";

interface KickBarProps {
  kick: Kick;
  /** The rocket as calibrations have found it, and the one that flies; null for that of the file. */
  rockets: readonly Calibrated[];
  rocket: Calibrated | null;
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

/** No calibration has this id. */
const FROM_THE_FILE = "";

const differences = ({ corrections }: Calibrated, parameters: readonly ParameterInfo[]): string => parameters.filter((p) => corrections[p.name]).map((p) => correctionText(p, corrections[p.name]!)).join("; ");

/** What the controllers are put to. */
export function KickBar({ kick, rockets, rocket, flying, slow, end }: KickBarProps) {
  const { data: parameters } = useParameters();
  return (
    <div className={styles.kick} data-rockets={rockets.length > 0 || undefined}>
      {rockets.length > 0 && (
        <Field label="Rocket">
          {(id) => (
            <span {...tip(`${rocket ? `${differences(rocket, parameters ?? [])}, as this calibration has found. ` : "As it is in its file, or as a calibration has found it. "}The charts of its stability are always about the rocket in the file.`)}>
              <Select
                id={id} size="sm" value={rocket?.id ?? FROM_THE_FILE} onChange={(calibration) => usePage.setState({ calibration })}
                options={[{ value: FROM_THE_FILE, label: "As in its file" }, ...rockets.map(({ id: value, name }) => ({ value, label: `As in ${name}` }))]}
              />
            </span>
          )}
        </Field>
      )}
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
