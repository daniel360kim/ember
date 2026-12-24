import type { LaunchSpec } from "../../../api/specs";
import type { FieldError, JsonSchema } from "../../../api/types";
import { compassPoint } from "../../../domain/weather";
import { SchemaForm, type Widgets } from "../../../form";
import { Button } from "../../../ui";
import styles from "../fly.module.css";
import { TowardsControl } from "./Compass";

interface LaunchProps {
  schema: JsonSchema;
  value: LaunchSpec;
  /** What the setup started from. */
  usual: LaunchSpec;
  errors: readonly FieldError[];
  onChange: (launch: LaunchSpec) => void;
  /** Direction the wind comes from, if it is set by hand. */
  windFrom: number | null;
}

const LEAD = ["mode", "rail_length", "elevation_deg", "azimuth_deg", "velocity"];
const GUIDE = ["rail_length", "rail_friction"];
const OMIT: Record<LaunchSpec["mode"], string[]> = { rail: ["velocity"], pad: [...GUIDE, "velocity"], free: GUIDE };
const LABELS = { mode: "Start", rail_length: "Guided length", azimuth_deg: "Leans towards", height: "Tail above ground", roll_deg: "Roll", rail_friction: "Friction", velocity: "Velocity" };
const CHOICES = { mode: [{ value: "rail", label: "Rail or rod" }, { value: "pad", label: "Free on a pad" }, { value: "free", label: "In the air" }] };
const WIDGETS: Widgets = { azimuth_deg: { component: TowardsControl } };

const isVertical = (launch: LaunchSpec): boolean => launch.elevation_deg >= 89.95;

/** What guides it at first, and which way that points. */
export function Launch({ schema, value, usual, errors, onChange, windFrom }: LaunchProps) {
  const vertical = isVertical(value);
  return (
    <div className={styles.fields}>
      <SchemaForm
        schema={schema} model="LaunchSpec" at="launch" value={value} defaults={usual} errors={errors} onChange={onChange}
        lead={LEAD} omit={vertical ? [...OMIT[value.mode], "azimuth_deg"] : OMIT[value.mode]} labels={LABELS} choices={CHOICES} widgets={WIDGETS}
      />
      {!vertical && windFrom !== null && Math.round(windFrom) !== Math.round(value.azimuth_deg) && (
        <Button size="sm" variant="quiet" className={styles.besideLabel} onClick={() => onChange({ ...value, azimuth_deg: windFrom })}>
          Into the wind, {compassPoint(windFrom)}
        </Button>
      )}
    </div>
  );
}
