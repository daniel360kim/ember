import { useState } from "react";
import type { FieldError, JsonSchema } from "../../../api/types";
import { parameterGroup, parametersByGroup } from "../../../domain/parameters";
import { DispersionControl, SchemaForm, type WidgetProps, type Widgets } from "../../../form";
import { plural } from "../../../lib/format";
import { useParameters } from "../../../state/catalog";
import { useVehicle } from "../../../state/vehicle";
import { Button, Dialog, Field, NumberField, Segmented, TextField } from "../../../ui";
import styles from "../fly.module.css";
import { useSetup } from "../page";
import { FLIGHTS, variableGroups, withFlights, type Mission } from "./mission";

interface BatchProps {
  schema: JsonSchema;
  mission: Mission;
  errors: readonly FieldError[];
  onChange: (mission: Mission) => void;
  /** Name of the run when nobody gives it another one. */
  suggestion: string;
}

const KINDS = [
  { value: "one", label: "One flight" },
  { value: "many", label: "Monte Carlo" },
] as const;

/** One flight, or many that differ by chance. */
export function Batch({ schema, mission, errors, onChange, suggestion }: BatchProps) {
  const vehicle = useVehicle((s) => s.draft)!;
  const { data: parameters } = useParameters();
  const [editing, setEditing] = useState(false);
  const many = mission.flights > 1;
  const change = (flights: number) => onChange(withFlights(mission, flights, vehicle, parameters ?? []));
  const varied = Object.keys(mission.dispersions.parameters);
  const groups = parametersByGroup((parameters ?? []).filter((p) => varied.includes(p.name)));
  return (
    <div className={styles.fields}>
      <Segmented label="One flight or many" size="sm" className={styles.wide} options={KINDS} value={many ? "many" : "one"} onChange={(kind) => change(kind === "many" ? FLIGHTS : 1)} />
      {many && (
        <>
          <Field label="Number of flights">{(id) => <NumberField id={id} value={mission.flights} min={2} max={100_000} integer onChange={(n) => n !== null && change(n)} />}</Field>
          <div className={styles.varied}>
            <div>
              <p>{varied.length === 0 ? "Nothing varies" : `${plural(varied.length, "parameter")} vary`}</p>
              <p className={styles.hint}>{varied.length === 0 ? "All flights will be the same." : groups.map(([group, members]) => `${parameterGroup(group)} ${members.length}`).join(", ")}</p>
            </div>
            <Button size="sm" onClick={() => setEditing(true)}>
              Edit
            </Button>
          </div>
        </>
      )}
      <Field label="Name">{(id) => <TextField id={id} value={mission.name} placeholder={suggestion} onChange={(name) => onChange({ ...mission, name })} />}</Field>
      {editing && <Spreads schema={schema} mission={mission} errors={errors} onChange={onChange} onClose={() => setEditing(false)} />}
    </div>
  );
}

/** Which parameters differ from flight to flight, and by how much. */
function Spreads({ schema, mission, errors, onChange, onClose }: Omit<BatchProps, "suggestion"> & { onClose: () => void }) {
  return (
    <Dialog title="What varies between the flights" width={600} onClose={onClose} footer={<Button onClick={onClose}>Done</Button>}>
      <p className={styles.hint}>
        The first flight is always nominal. Every other one draws each ticked parameter at random between its limits, on its own. Factors multiply, the others add.
      </p>
      <SchemaForm schema={schema} model="DispersionSpec" at="dispersions" value={mission.dispersions} errors={errors} omit={ENABLED} widgets={WIDGETS} onChange={(dispersions) => onChange({ ...mission, dispersions })} />
    </Dialog>
  );
}

const ENABLED = ["enabled"];

/** Without what makes no difference to this vehicle and this flight. */
function RelevantDispersions(props: WidgetProps<Mission["dispersions"]["parameters"] | null>) {
  const vehicle = useVehicle((s) => s.draft);
  const setup = useSetup();
  return <DispersionControl {...props} expanded groups={vehicle && setup ? variableGroups(setup.mission, vehicle) : undefined} />;
}

const WIDGETS: Widgets = { "DispersionSpec.parameters": { component: RelevantDispersions, block: "bare" } };

/** "200 flights, 31 parameters vary" */
export function batchText({ flights, dispersions }: Mission): string {
  return flights === 1 ? "One" : `${plural(flights, "flight")}, ${plural(Object.keys(dispersions.parameters).length, "parameter")} vary`;
}
