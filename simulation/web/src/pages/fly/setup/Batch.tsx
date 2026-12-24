import type { FieldError, JsonSchema } from "../../../api/types";
import { correctionText, correctionsIn, typicalDispersion, usualDispersions, useVehicleParameters } from "../../../domain/parameters";
import { Spreads } from "../../../form";
import { plural } from "../../../lib/format";
import { useVehicle } from "../../../state/vehicle";
import { Button, Field, NumberField, Segmented, TextField } from "../../../ui";
import styles from "../fly.module.css";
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
  const parameters = useVehicleParameters() ?? [];
  const groups = variableGroups(mission, vehicle);
  const many = mission.flights > 1;
  const change = (flights: number) => onChange(withFlights(mission, flights));
  const chosen = mission.dispersions?.parameters ?? {};
  const { parameters: values } = correctionsIn(mission.dispersions);
  const found = parameters.filter((p) => values[p.name]);
  const [every, middle] = [found.filter((p) => !many || chosen[p.name]!.distribution === "fixed"), found.filter((p) => many && chosen[p.name]!.distribution !== "fixed")];
  const texts = (some: typeof found) => some.map((p) => correctionText(p, values[p.name]!.low)).join("; ");
  const release = () => onChange({ ...mission, dispersions: { enabled: true, parameters: { ...chosen, ...Object.fromEntries(found.map((p) => [p.name, typicalDispersion(p)])) } } });
  return (
    <div className={styles.fields}>
      <Segmented label="One flight or many" size="sm" className={styles.wide} options={KINDS} value={many ? "many" : "one"} onChange={(kind) => change(kind === "many" ? FLIGHTS : 1)} />
      {many && (
        <>
          <Field label="Number of flights">{(id) => <NumberField id={id} value={mission.flights} min={2} max={100_000} integer onChange={(n) => n !== null && change(n)} />}</Field>
          <Spreads schema={schema} at="dispersions" value={mission.dispersions} usual={usualDispersions(parameters, groups)} errors={errors} groups={groups} onChange={(dispersions) => onChange({ ...mission, dispersions })}>
            The first flight is always nominal. Every other one draws each ticked parameter at random between its limits, on its own.
          </Spreads>
        </>
      )}
      {found.length > 0 && (
        <div className={styles.corrections}>
          <p>
            {every.length > 0 && `Corrected in every flight, as after a calibration: ${texts(every)}. `}
            {middle.length > 0 && `The flights vary around what a calibration has found, and the nominal one has just that: ${texts(middle)}.`}
          </p>
          <Button size="sm" onClick={release}>
            Take out
          </Button>
        </div>
      )}
      <Field label="Name">{(id) => <TextField id={id} value={mission.name} placeholder={suggestion} onChange={(name) => onChange({ ...mission, name })} />}</Field>
    </div>
  );
}

/** "200 flights, 31 parameters vary" */
export function batchText({ flights, dispersions }: Mission): string {
  return flights === 1 ? "One" : `${plural(flights, "flight")}, ${dispersions ? `${plural(Object.keys(dispersions.parameters).length, "parameter")} vary` : "all varies as usual"}`;
}
