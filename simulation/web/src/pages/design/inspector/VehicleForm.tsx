import type { Airbrakes, MeasuredMass, Stage, VehicleSpec } from "../../../api/specs";
import type { Analysis, FieldError, JsonSchema } from "../../../api/types";
import { SchemaForm, type WidgetProps } from "../../../form";
import { plural } from "../../../lib/format";
import { useDatabases } from "../../../state/catalog";
import { useVehicle } from "../../../state/vehicle";
import { Section, Select, Toggle } from "../../../ui";
import styles from "../design.module.css";
import { serverName } from "../places";
import { COMPONENT_WIDGETS, editAt } from "./fields";

interface FormProps<T> {
  schema: JsonSchema;
  value: T;
  errors: readonly FieldError[];
}

const VEHICLE_OMIT = ["stages", "metadata"];
const VEHICLE_LABELS = {
  avionics: "Flight computer and sensors", structure: "Bending", aero: "Aerodynamic model", reaction_wheel: "Roll control wheel",
  imu: "IMU", "Avionics.station": "IMU station", "Avionics.offset_xy": "IMU lateral offset", "Structure.frequency_hz": "First bending frequency",
};

/** Results of CFD or a wind tunnel that the workspace has. The Aero page makes them and shows what they change. */
function DatabaseControl({ id, value, onChange }: WidgetProps<string | null>) {
  const { data: files } = useDatabases();
  const shape = useVehicle((s) => s.analysis?.geometry);
  const options = [
    { value: "", label: "Built-in model" },
    ...(files ?? []).map((f) => ({ value: f.file, label: f.id, hint: f.error ? "cannot be used" : f.geometry && f.geometry !== shape ? "for another shape" : f.samples && plural(f.samples.length, "sample") })),
  ];
  if (value && files && !files.some((f) => f.file === value)) options.push({ value, label: value.split("/").at(-1)!, hint: "not found" });
  return <Select id={id} options={options} value={value ?? ""} onChange={(file) => onChange(file || null)} />;
}

const VEHICLE_WIDGETS = { "AeroOptions.database": { component: DatabaseControl } };

/** Settings of the vehicle as a whole. */
export function VehicleForm({ schema, value, errors }: FormProps<VehicleSpec>) {
  const change = (next: VehicleSpec, field: string) => editAt("", field === "airbrakes" && next.airbrakes ? { ...next, airbrakes: sized(next.airbrakes) } : next, field);
  return <SchemaForm schema={schema} value={value} errors={errors} omit={VEHICLE_OMIT} widgets={VEHICLE_WIDGETS} labels={VEHICLE_LABELS} onChange={change} />;
}

/** New airbrakes have no size yet; a fifth of the cross-section, behind the middle, is a plausible start. */
function sized(brakes: Airbrakes): Airbrakes {
  const { analysis } = useVehicle.getState();
  const known = (value: number | null, otherwise: number) => value ?? Number(otherwise.toPrecision(2));
  return { ...brakes, area: known(brakes.area, 0.2 * (analysis?.ref_area ?? 0.0045)), station: known(brakes.station, 0.4 * (analysis?.length ?? 1)) };
}

const STAGE_OMIT = ["body", "parts", "motors", "cad", "measured"];
const TOP_STAGE_OMIT = [...STAGE_OMIT, "separation"];
const STAGE_LEAD = ["name"];
const STAGE_LABELS = { "Stage.separation": "Drops off" };

/** `index`: position of the stage, uppermost first. */
export function StageForm({ schema, value, errors, index, analysis }: FormProps<Stage> & { index: number; analysis: Analysis | null }) {
  const path = `stages.${index}`;
  return (
    <>
      <SchemaForm
        schema={schema}
        model="Stage"
        at={path}
        value={value}
        errors={errors.filter((e) => !e.path.startsWith(`${path}.measured.`))}
        omit={index === 0 ? TOP_STAGE_OMIT : STAGE_OMIT}
        lead={STAGE_LEAD}
        widgets={COMPONENT_WIDGETS}
        labels={STAGE_LABELS}
        onChange={(next, field) => editAt(path, next, field)}
      />
      <Measurements schema={schema} value={value.measured} errors={errors} index={index} analysis={analysis} />
    </>
  );
}

const MEASURED_LABELS = { "MeasuredMass.mass": "Mass", "MeasuredMass.cg": "Centre of gravity", "MeasuredMass.inertia": "Inertia" };

function Measurements({ schema, value, errors, index, analysis }: FormProps<MeasuredMass | null> & { index: number; analysis: Analysis | null }) {
  const path = `stages.${index}.measured`;
  const start = () => editAt(path, airframe(index, analysis), "on");
  return (
    <Section title="Bench measurements" className={styles.formSection}>
      <Toggle label="Use weighed mass and balance" checked={value !== null} onChange={(on) => (on ? start() : editAt(path, null, "on"))} />
      <p className={styles.hint}>
        {value === null
          ? "Weigh this stage without its motors and balance it on an edge. The two numbers then replace the sum of its parts in every flight."
          : "These replace the sum of the parts of this stage. Motors come on top."}
      </p>
      {value !== null && <SchemaForm schema={schema} model="MeasuredMass" at={path} value={value} errors={errors} labels={MEASURED_LABELS} onChange={(next, field) => editAt(path, field === "inertia" ? withInertia(next, analysis) : next, field)} />}
    </Section>
  );
}

/** A measured inertia starts from the computed one as well, if that is of this stage alone. */
function withInertia(measured: MeasuredMass, analysis: Analysis | null): MeasuredMass {
  const blank = measured.inertia?.some((v) => v === null);
  if (!blank || !analysis || useVehicle.getState().draft!.stages.length > 1) return measured;
  return { ...measured, inertia: analysis.inertia.empty.map((v) => Number(v.toPrecision(3))) as MeasuredMass["inertia"] };
}

/** Starts from what the parts add up to, so that a missing measurement is at least plausible. */
function airframe(index: number, analysis: Analysis | null): MeasuredMass {
  const spec = useVehicle.getState().draft!;
  const stage = spec.stages[index]!;
  const own = new Set([...stage.body.map((_, i) => `body.${i}`), ...stage.parts.map((_, i) => `parts.${i}`)].map((p) => serverName(spec, `stages.${index}.${p}`)));
  const items = analysis?.items.filter((item) => own.has(item.name) || (stage.cad && item.kind === "cad")) ?? [];
  const mass = items.reduce((sum, item) => sum + item.mass, 0);
  const tail = Math.min(...stage.body.map((c, i) => analysis?.stations[serverName(spec, `stages.${index}.body.${i}`) ?? c.name]?.[0] ?? 0), Infinity);
  const cg = mass > 0 ? items.reduce((sum, item) => sum + item.mass * item.cg, 0) / mass - (Number.isFinite(tail) ? tail : 0) : 0;
  const rounded = (v: number) => Number(v.toFixed(4));
  return { mass: rounded(mass) || 0.5, cg: [0, 0, rounded(cg)], inertia: null, products: [0, 0, 0] };
}
