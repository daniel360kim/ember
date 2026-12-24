import { Spreads } from "../../../form";
import type { JsonSchema } from "../../../api/types";
import { usualDispersions, useVehicleParameters } from "../../../domain/parameters";
import { Field, NumberField } from "../../../ui";
import { groupsFor, type Conditions } from "../conditions";
import styles from "../control.module.css";
import { usePage, type Design } from "../page";

const SPEED = { unit: "m/s" };
const SHARE = { unit: "", display_unit: "%", display_scale: 100 };
const LENGTH = { unit: "m" };

/** Weather, start and differences between the rockets, for a job of this page. All jobs share them. `schema`: of the job. */
export function ConditionsForm({ schema, design }: { schema: JsonSchema; design: Design }) {
  const conditions = usePage((s) => s.conditions);
  const parameters = useVehicleParameters();
  const groups = groupsFor(design);
  const set = (changes: Partial<Conditions>) => usePage.setState({ conditions: { ...conditions, ...changes } });
  return (
    <div className={styles.conditions}>
      <Field label="Steady wind">{(id) => <NumberField id={id} value={conditions.wind} meta={SPEED} min={0} max={30} onChange={(wind) => wind !== null && set({ wind })} />}</Field>
      <Field label="Turbulence">{(id) => <NumberField id={id} value={conditions.turbulence} meta={SHARE} min={0} max={1} onChange={(turbulence) => turbulence !== null && set({ turbulence })} />}</Field>
      <Field label="Rail or rod">{(id) => <NumberField id={id} value={conditions.rod} meta={LENGTH} nullable placeholder="none, a pad" min={0} minExclusive max={30} onChange={(rod) => set({ rod })} />}</Field>
      {parameters && (
        <Spreads schema={schema} at="dispersions" value={conditions.dispersions} usual={usualDispersions(parameters, groups)} groups={groups} onChange={(dispersions) => set({ dispersions })}>
          Every flight draws each ticked parameter at random between its limits, on its own.
        </Spreads>
      )}
    </div>
  );
}
