import { createContext, useContext, useEffect, useRef, useState } from "react";
import type { Ignition, Placement, RecoveryTrigger } from "../../../api/specs";
import type { MassLine, Part } from "../../../api/types";
import { SchemaForm, type WidgetProps, type Widgets } from "../../../form";
import { formatNumber } from "../../../lib/format";
import { setIn } from "../../../lib/path";
import type { UnitMeta } from "../../../lib/units";
import { useSchemas } from "../../../state/catalog";
import { useVehicle, vehicle } from "../../../state/vehicle";
import { NumberField, Segmented, Select, TextField, tip } from "../../../ui";
import { useDesign } from "../design";
import styles from "../design.module.css";
import { attach, hostOf, rename, whyNotNamed } from "../edits";
import { componentAt, placeOf } from "../places";
import { axialLength, reanchor } from "../sizes";

/** What the controls below have to know about the component they belong to. */
export interface Inspected {
  path: string;
  /** Its line in the mass budget. */
  line: MassLine | null;
  /** Its extent in the vehicle, [aft, fore]. */
  station: readonly [number, number] | null;
  /** Names of the parts of its stage's CAD model. */
  cadParts: readonly string[];
}

export const InspectedContext = createContext<Inspected>({ path: "", line: null, station: null, cadParts: [] });
export const InspectedProvider = InspectedContext.Provider;

export const GRAMS: UnitMeta = { unit: "kg", display_unit: "g", display_scale: 1000 };
const MILLIMETRES: UnitMeta = { unit: "m", display_unit: "mm", display_scale: 1000 };

/**
 * A name takes effect when it is finished: others refer to it, and half a name may be that of
 * something else.
 */
function NameControl({ value, id }: WidgetProps<string>) {
  const { path } = useContext(InspectedContext);
  const spec = useVehicle((s) => s.draft)!;
  const [draft, setDraft] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const renames = useDesign((s) => s.renames);
  const seen = useRef(renames);
  useEffect(() => {
    if (seen.current === renames) return;
    seen.current = renames;
    input.current?.focus();
    input.current?.select();
  }, [renames]);
  const problem = draft === null ? null : whyNotNamed(spec, path, draft.trim());
  const finish = () => {
    if (draft !== null && !problem && draft.trim() !== value) vehicle.edit(rename(spec, path, draft.trim()));
    setDraft(null);
  };
  return (
    <>
      <TextField
        ref={input}
        id={id}
        value={draft ?? value}
        invalid={problem !== null}
        onChange={setDraft}
        onBlur={finish}
        onKeyDown={(event) => {
          if (event.key === "Enter") finish();
          if (event.key !== "Escape" || draft === null) return;
          event.preventDefault();
          setDraft(null);
        }}
      />
      {problem && <p className={styles.fieldProblem}>{problem}</p>}
    </>
  );
}

/** The body component a part belongs to. Blank in a file means the aft-most one, which is named here. */
function ParentControl({ value, onChange, id, invalid }: WidgetProps<string | null>) {
  const { path, cadParts } = useContext(InspectedContext);
  const spec = useVehicle((s) => s.draft)!;
  const { stage: s } = placeOf(path);
  const stage = spec.stages[s]!;
  if (stage.cad) {
    const options = [{ value: "", label: "The whole model" }, ...cadParts.map((name) => ({ value: name, label: name }))];
    return <Select id={id} options={options} value={value ?? ""} invalid={invalid} onChange={(name) => onChange(name || null)} />;
  }
  const options = spec.stages.flatMap((other, k) =>
    other.body.map((c, i) => ({ value: `stages.${k}.body.${i}`, label: c.name, group: spec.stages.length > 1 ? other.name : undefined })),
  );
  const host = hostOf(stage, componentAt(spec, path) as Part);
  return <Select id={id} options={options} value={host < 0 ? null : `stages.${s}.body.${host}`} placeholder={value ?? "Choose"} invalid={invalid} onChange={(onto) => vehicle.edit(attach(spec, path, onto).spec)} />;
}

const ANCHORS = [
  { value: "fore", label: "Fore", hint: "Measured from the end of the parent towards the nose" },
  { value: "middle", label: "Mid" },
  { value: "aft", label: "Aft", hint: "Measured from the end of the parent towards the tail" },
] as const;

/** Distance from one end of the parent. Changing the end does not move the part. */
function PlacementControl({ value, onChange, id, invalid }: WidgetProps<Placement>) {
  const { path } = useContext(InspectedContext);
  const spec = useVehicle((s) => s.draft)!;
  const { stage: s } = placeOf(path);
  const stage = spec.stages[s]!;
  const part = componentAt(spec, path) as Part;
  const room = stage.body[hostOf(stage, part)]?.length;
  const length = axialLength(part);
  const move = (anchor: Placement["anchor"]) => onChange(room === undefined ? { ...value, anchor } : reanchor(value, anchor, length, room));
  return (
    <div className={styles.placement}>
      <Segmented label="Measured from" size="sm" options={ANCHORS} value={value.anchor} onChange={move} />
      <div {...tip("Distance from there, positive towards the nose")}>
        <NumberField id={id} value={value.offset} meta={MILLIMETRES} invalid={invalid} onChange={(offset) => offset !== null && onChange({ ...value, offset })} />
      </div>
    </div>
  );
}

/** The scales against the calculator: blank uses the mass by size and material. */
function WeighedMassControl({ value, onChange, id, invalid }: WidgetProps<number | null>) {
  const { line } = useContext(InspectedContext);
  const computed = value === null ? line?.mass : line?.computed;
  return (
    <>
      <NumberField id={id} nullable min={0} value={value} meta={GRAMS} invalid={invalid} placeholder={computed == null ? "not weighed" : `${formatNumber(computed * 1000, 3)} computed`} onChange={onChange} />
      {value !== null && computed != null && <p className={`num ${styles.caption}`}>{formatNumber(computed * 1000, 3)} g by size and material</p>}
    </>
  );
}

/** Fields that mean something for each event; the others would only be in the way. */
const USED: Record<string, readonly string[]> = {
  launch: ["delay"], time: ["time", "delay"], apogee: ["delay"], altitude: ["altitude", "delay"], burnout: ["after", "delay"], command: ["delay"], never: [],
};

/** When something happens in flight: what sets it off, and what else matters for that. */
function EventControl({ value, onChange, path }: WidgetProps<Ignition | RecoveryTrigger>) {
  const { path: at } = useContext(InspectedContext);
  const { data: schemas } = useSchemas();
  const spec = useVehicle((s) => s.draft)!;
  const errors = useVehicle((s) => s.errors);
  if (!schemas) return null;
  const used = USED[value.event] ?? [];
  const recovery = "time" in value;
  const mounts = spec.stages.flatMap((stage) => stage.motors).filter((m) => m !== componentAt(spec, at)).map((m) => ({ value: m.name, label: m.name }));
  return (
    <SchemaForm
      schema={schemas.vehicle}
      model={recovery ? "RecoveryTrigger" : "Ignition"}
      at={`${at}.${path.join(".")}`}
      value={value}
      errors={errors}
      lead={["event", ...used]}
      omit={["time", "delay", "altitude", "after"].filter((field) => !used.includes(field))}
      choices={{ after: mounts }}
      labels={EVENT_LABELS}
      onChange={onChange}
    />
  );
}

const EVENT_LABELS = { event: "On", after: "Burnout of", altitude: "Height", time: "After liftoff" };

export const COMPONENT_WIDGETS: Widgets = {
  trigger: { component: EventControl, block: true },
  ignition: { component: EventControl, block: true },
  separation: { component: EventControl, block: true },
  name: { component: NameControl },
  parent: { component: ParentControl },
  placement: { component: PlacementControl },
  mass_override: { component: WeighedMassControl },
};

/** Writes one node of the vehicle back, as an edit that merges with the previous one of the same field. */
export function editAt(path: string, next: unknown, field: string): void {
  const { draft } = useVehicle.getState();
  if (draft) vehicle.edit(setIn(draft, path ? path.split(".") : [], next), `${path}.${field}`);
}
