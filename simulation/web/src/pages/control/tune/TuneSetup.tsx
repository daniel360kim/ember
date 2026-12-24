import type { JsonSchema, RunInfo } from "../../../api/types";
import { CONTROLLERS, controllerText } from "../../../domain/controllers";
import { runDuration } from "../../../domain/run";
import { RunList } from "../../../domain/RunList";
import { formatDuration, formatNumber } from "../../../lib/format";
import { useParameters } from "../../../state/catalog";
import { useRuns } from "../../../state/runs";
import { useVehicle } from "../../../state/vehicle";
import { Button, Checkbox, Field, NumberField, Segmented, Slider, SlidersIcon, TextField, tip, useCommands } from "../../../ui";
import styles from "../control.module.css";
import { ConditionsForm } from "../jobs/ConditionsForm";
import { useStart } from "../jobs/useStart";
import { fieldName } from "../design/names";
import { usePage, type Design } from "../page";
import { CANDIDATES, gainsText, suggestedName, tuneConfig, TUNED, tunedFields, tuneSummary, tuningProblem, type Bound, type TuneSettings } from "./tuning";

const METHODS = [
  { value: "cma", label: "Evolution", hint: "Flies 16 candidates at a time and moves towards the better ones. Works for every controller." },
  { value: "gradient", label: "Gradient", hint: "Follows the slope of the score through the simulator. Quicker, for the PID only." },
] as const;

interface TuneSetupProps {
  /** Of a tuning. */
  schema: JsonSchema;
  design: Design;
}

/** What a search of gains may change, what counts, and how long it takes. */
export function TuneSetup({ schema, design }: TuneSetupProps) {
  const settings = usePage((s) => s.tuning);
  const { controller } = design;
  const set = (changes: Partial<TuneSettings>) => usePage.setState({ tuning: { ...settings, ...changes } });
  const fields = tunedFields(schema, CONTROLLERS[controller.type].model, controller, settings.bounds);
  const bound = (name: string, changes: Partial<Bound>) => {
    const { on, low, high } = fields.find((f) => f.name === name)!;
    set({ bounds: { ...settings.bounds, [name]: { on, low, high, ...changes } } });
  };
  const candidates = settings.method === "cma" ? CANDIDATES : 1;
  const flights = candidates * settings.flights * settings.iterations;
  return (
    <div className={styles.job}>
      <div className={styles.jobColumns}>
        <div className={styles.jobForm}>
          <section>
            <h2>Search better gains</h2>
            <p className={styles.hint}>
              Many candidates fly the same burns, each with a rocket and air that are a little off, and what holds the rocket upright best wins. The search starts from {controllerText(controller)}, on the left, and does not change it.
            </p>
          </section>
          {TUNED[controller.type] ? (
            <>
              <section>
                <h3 className="section">What may change</h3>
                <table className={styles.bounds}>
                  <thead>
                    <tr>
                      <th />
                      <th scope="col">Now</th>
                      <th scope="col">From</th>
                      <th scope="col">To</th>
                    </tr>
                  </thead>
                  <tbody>
                    {fields.map(({ name, on, low, high, value, meta, range }) => (
                      <tr key={name}>
                        <th scope="row">
                          <Checkbox label={fieldName(controller.type, name)} checked={on} onChange={(next) => bound(name, { on: next })} />
                        </th>
                        <td className="num">{formatNumber(value, 3)}</td>
                        <td>{on && <NumberField size="sm" aria-label={`${name}, lower limit`} value={low} meta={meta} {...range} digits={3} invalid={low >= high} onChange={(v) => v !== null && bound(name, { low: v })} />}</td>
                        <td>{on && <NumberField size="sm" aria-label={`${name}, upper limit`} value={high} meta={meta} {...range} digits={3} invalid={low >= high} onChange={(v) => v !== null && bound(name, { high: v })} />}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </section>
              <section>
                <h3 className="section">Which flights count</h3>
                <div className={styles.robustness}>
                  <span>All alike</span>
                  <Slider label="Weight of the worst flights" min={0} max={1} step={0.05} value={settings.robustness} valueText={`${Math.round(100 * settings.robustness)} percent`} onChange={(robustness) => set({ robustness })} />
                  <span>The worst</span>
                </div>
                <p className={styles.hint}>{robustnessText(settings.robustness)}</p>
              </section>
              <section>
                <h3 className="section">In which conditions</h3>
                <ConditionsForm schema={schema} design={design} />
              </section>
              <section>
                <h3 className="section">How long</h3>
                <div className={styles.effort}>
                  <Field label="Method">
                    {() => <Segmented label="Method" options={METHODS.map((m) => ({ ...m, disabled: m.value === "gradient" && controller.type !== "pid" }))} value={settings.method} onChange={(method) => set({ method })} />}
                  </Field>
                  <Field label="Rounds">{(id) => <NumberField id={id} value={settings.iterations} integer min={1} max={1000} onChange={(iterations) => iterations !== null && set({ iterations })} />}</Field>
                  <Field label="Flights per candidate">{(id) => <NumberField id={id} value={settings.flights} integer min={1} max={4096} onChange={(n) => n !== null && set({ flights: n })} />}</Field>
                </div>
                <p className={styles.hint}>
                  {flights.toLocaleString("en-US")} burns, then 200 flights each to compare the result with the gains of now. <LastTime />
                </p>
                <Field label="Name" className={styles.jobName}>{(id) => <TextField id={id} value={settings.name} placeholder={suggestedName(design)} onChange={(name) => set({ name })} />}</Field>
              </section>
            </>
          ) : (
            <p>{tuningProblem(fields, settings, controller)}. Choose another controller on the left.</p>
          )}
        </div>
        <aside className={styles.jobAside}>
          <h3 className="section">Earlier searches</h3>
          <RunList kind="tune" noun="search" empty="None yet. Every search is kept here with its result." selected={null} main={null} result={resultOf} />
        </aside>
      </div>
    </div>
  );
}

function robustnessText(share: number): string {
  if (share <= 0.02) return "The average of all flights counts.";
  if (share >= 0.98) return "Only the worst tenth of the flights counts.";
  return `The worst tenth of the flights makes up ${Math.round(100 * share)} % of the score, the average of all the rest.`;
}

function resultOf(run: RunInfo): string {
  const summary = tuneSummary(run.summary);
  return summary ? gainsText(summary.gains, (name) => fieldName(summary.controller.type, name, true)) : "";
}

function LastTime() {
  const last = useRuns("tune").find((r) => r.status === "done");
  return last ? <>The last search took {formatDuration(runDuration(last))}.</> : null;
}

/** The button that starts the search. */
export function StartTuning({ schema, design }: TuneSetupProps) {
  const settings = usePage((s) => s.tuning);
  const conditions = usePage((s) => s.conditions);
  const vehicle = useVehicle((s) => s.draft)!;
  const invalid = useVehicle((s) => s.errors.length > 0);
  const { data: parameters } = useParameters();
  const { busy, start } = useStart("tune");
  const { controller } = design;
  const fields = tunedFields(schema, CONTROLLERS[controller.type].model, controller, settings.bounds);
  const reason = invalid ? "The design is not valid" : !parameters ? "Loading" : tuningProblem(fields, settings, controller);
  const run = () => void start({ ...tuneConfig(settings, fields, design, conditions, schema, parameters!), vehicle });
  useCommands([{ id: "control.tune", section: "Control", title: "Start the search", icon: SlidersIcon, keys: "mod+enter", disabled: reason !== null || busy, run }]);
  return (
    <span {...tip(reason ?? "Start the search", { keys: reason ? undefined : "mod+enter" })}>
      <Button variant="primary" icon={SlidersIcon} busy={busy} disabled={reason !== null} onClick={run}>
        Start the search
      </Button>
    </span>
  );
}
