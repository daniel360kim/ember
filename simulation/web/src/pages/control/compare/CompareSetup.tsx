import { useMemo } from "react";
import type { JsonSchema, RunInfo } from "../../../api/types";
import { useSavedDesigns } from "../../../domain/controllers";
import { runDuration } from "../../../domain/run";
import { RunList } from "../../../domain/RunList";
import { MOST_COMPARED } from "../../../domain/slots";
import { formatDuration, formatNumber, plural } from "../../../lib/format";
import { useMeta, useParameters } from "../../../state/catalog";
import { useRuns } from "../../../state/runs";
import { useVehicle } from "../../../state/vehicle";
import { Button, Checkbox, CompareIcon, Field, NumberField, TextField, tip, useCommands } from "../../../ui";
import styles from "../control.module.css";
import { canSteer } from "../data";
import { ConditionsForm } from "../jobs/ConditionsForm";
import { useStart } from "../jobs/useStart";
import { usePage, type Design } from "../page";
import { compareConfig, comparisonName, entrantsFor, usualChoice, type CompareSettings, type Entrant, type EntrantGroup } from "./entrants";

interface CompareSetupProps {
  /** Of a comparison, and of a mission. */
  schema: JsonSchema;
  mission: JsonSchema;
  design: Design;
}

function useEntrants(mission: JsonSchema, design: Design): { groups: EntrantGroup[]; chosen: Entrant[] } {
  const saved = useSavedDesigns();
  const trainings = useRuns("train");
  const wanted = usePage((s) => s.comparing.chosen);
  // Progress reports change the runs all the time; only which there are matters here.
  const known = trainings.map((r) => `${r.id} ${r.name} ${r.status}`).join();
  const groups = useMemo(() => entrantsFor(mission, design, saved, trainings), [mission, design, saved, known]);
  return useMemo(() => {
    const ids = wanted ?? usualChoice(groups, design);
    return { groups, chosen: groups.flatMap((g) => g.entrants).filter((e) => ids.includes(e.id)) };
  }, [groups, wanted, design]);
}

/** Who flies against whom, and through what. */
export function CompareSetup({ schema, mission, design }: CompareSetupProps) {
  const settings = usePage((s) => s.comparing);
  const { groups, chosen } = useEntrants(mission, design);
  const { data: meta } = useMeta();
  const set = (changes: Partial<CompareSettings>) => usePage.setState({ comparing: { ...settings, ...changes } });
  const ids = chosen.map((e) => e.id);
  const toggle = (id: string, on: boolean) => set({ chosen: on ? [...ids, id] : ids.filter((other) => other !== id) });
  return (
    <div className={styles.job}>
      <div className={styles.jobColumns}>
        <div className={styles.jobForm}>
          <section>
            <h2>Compare controllers</h2>
            <p className={styles.hint}>Every controller flies the same rockets through the same air, so they can be compared flight by flight. That tells two of them apart with far fewer flights than two averages would.</p>
          </section>
          <section>
            <h3 className="section">Who flies</h3>
            <div className={styles.entrants}>
              {groups.map((group) => (
                <fieldset key={group.title}>
                  <legend>{group.title}</legend>
                  {group.entrants.map((e) => {
                    const on = ids.includes(e.id);
                    const absent = e.controller.type === "firmware" && meta?.tools.compiler === false;
                    return (
                      <div key={e.id} className={styles.entrant} {...tip(absent ? "The firmware has to be compiled for this computer, which has no C++ compiler" : undefined)}>
                        <Checkbox label={e.name} checked={on} disabled={absent || (!on && ids.length >= MOST_COMPARED)} onChange={(next) => toggle(e.id, next)} />
                        <span className="dim">{e.about}</span>
                      </div>
                    );
                  })}
                </fieldset>
              ))}
            </div>
          </section>
          <section>
            <h3 className="section">In which conditions</h3>
            <ConditionsForm schema={schema} design={design} />
          </section>
          <section>
            <h3 className="section">Flights</h3>
            <div className={styles.effort}>
              <Field label="Flights for each">{(id) => <NumberField id={id} value={settings.flights} integer min={2} max={100_000} onChange={(flights) => flights !== null && set({ flights })} />}</Field>
              <Field label="Tilted at ignition by up to">{(id) => <NumberField id={id} value={settings.tiltDeg} meta={DEGREES} min={0} max={30} onChange={(tiltDeg) => tiltDeg !== null && set({ tiltDeg })} />}</Field>
              <Field label="Lost beyond a tilt of">{(id) => <NumberField id={id} value={settings.lostDeg} meta={DEGREES} min={1} max={180} onChange={(lostDeg) => lostDeg !== null && set({ lostDeg })} />}</Field>
            </div>
            <p className={styles.hint}>
              With {plural(settings.flights, "flight")} a controller that holds all of them holds at least {formatNumber(surelyHeld(settings.flights), 3)} % in the long run. <LastTime />
            </p>
            <Field label="Name" className={styles.jobName}>{(id) => <TextField id={id} value={settings.name} placeholder={comparisonName(chosen)} onChange={(name) => set({ name })} />}</Field>
          </section>
        </div>
        <aside className={styles.jobAside}>
          <h3 className="section">Earlier comparisons</h3>
          <RunList kind="evaluate" noun="comparison" empty="None yet. Every comparison is kept here with its flights." selected={null} main={null} result={resultOf} />
        </aside>
      </div>
    </div>
  );
}

const DEGREES = { unit: "deg" };

/** Lower end of the 95 % confidence interval (Wilson) if all flights are held, %. */
const surelyHeld = (n: number): number => 100 / (1 + 1.96 ** 2 / n);

const resultOf = ({ summary }: RunInfo): string => (typeof summary.best === "string" ? `${summary.best} is best of ${Object.keys((summary.contenders as object) ?? {}).length}` : "");

function LastTime() {
  const last = useRuns("evaluate").find((r) => r.status === "done");
  const contenders = Object.keys((last?.summary.contenders as object) ?? {}).length;
  return last && contenders > 0 ? <>The last comparison took {formatDuration(runDuration(last))} for {contenders} times {String(last.summary.flights)} flights.</> : null;
}

/** The button that starts the comparison. */
export function StartComparison({ schema, mission, design }: CompareSetupProps) {
  const settings = usePage((s) => s.comparing);
  const conditions = usePage((s) => s.conditions);
  const { chosen } = useEntrants(mission, design);
  const vehicle = useVehicle((s) => s.draft)!;
  const invalid = useVehicle((s) => s.errors.length > 0);
  const { data: parameters } = useParameters();
  const { busy, start } = useStart("evaluate");
  const empty = chosen.find((e) => !canSteer({ ...design, controller: e.controller }));
  const reason = invalid ? "The design is not valid" : !parameters ? "Loading" : chosen.length < 2 ? "Choose at least two controllers" : empty ? `${empty.name} needs a training to come from` : null;
  const run = () => void start({ ...compareConfig(settings, chosen, design, conditions, schema, parameters!), vehicle });
  useCommands([{ id: "control.compare", section: "Control", title: "Start the comparison", icon: CompareIcon, keys: "mod+enter", disabled: reason !== null || busy, run }]);
  return (
    <span {...tip(reason ?? "Start the comparison", { keys: reason ? undefined : "mod+enter" })}>
      <Button variant="primary" icon={CompareIcon} busy={busy} disabled={reason !== null} onClick={run}>
        Compare {plural(chosen.length, "controller")}
      </Button>
    </span>
  );
}
