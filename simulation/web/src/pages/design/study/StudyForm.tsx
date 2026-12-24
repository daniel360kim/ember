import type { ComponentProps } from "react";
import type { VehicleSpec } from "../../../api/specs";
import type { JsonSchema, RunInfo } from "../../../api/types";
import { navigate } from "../../../app/router";
import { guessText, usePace } from "../../../domain/pace";
import { runDuration } from "../../../domain/run";
import { RunList } from "../../../domain/RunList";
import { compassPoint, weatherText } from "../../../domain/weather";
import { Part as FormPart } from "../../../form";
import { Block } from "../../../form/Block";
import { plural } from "../../../lib/format";
import { useRuns } from "../../../state/runs";
import { Button, Checkbox, Field, NumberField, Select, TextField, tip } from "../../../ui";
import { launchText, type Mission } from "../../fly/setup/mission";
import { COMMON_LIMITS, METRICS, metricText, OBJECTIVES, sideText, type Objective } from "./metrics";
import { changeStudy, useStudies, useStudySetup, type Limit, type StudySettings, type StudySetup } from "./settings";
import { summaryText } from "./study";
import styles from "./study.module.css";

const GOALS = (Object.entries(OBJECTIVES) as [Objective, { label: string }][]).map(([value, { label }]) => ({ value, label }));

/** A part of the form. It remembers whether it is open. */
function Part({ id, ...props }: Omit<ComponentProps<typeof FormPart>, "open" | "onToggle"> & { id: string }) {
  const open = useStudies((s) => s.open[id]);
  return <FormPart {...props} open={open} onToggle={(next) => useStudies.setState((s) => ({ open: { ...s.open, [id]: next } }))} />;
}

/** Goal, limits and effort of a study, and the earlier ones. */
export function StudyForm({ spec, schema }: { spec: VehicleSpec; schema: JsonSchema }) {
  const setup = useStudySetup(spec, schema);
  const studies = useRuns("optimize");
  if (!setup) return null;
  const { settings, limits, conditions } = setup;
  const { objective, target, name } = settings;
  const on = limits.filter((l) => l.on);
  return (
    <div className={styles.form}>
      <Part id="goal" title="Goal" summary={OBJECTIVES[objective].label}>
        <div className={styles.fields}>
          <Field label="Look for">{(id) => <Select id={id} options={GOALS} value={objective} onChange={(next) => changeStudy({ objective: next })} />}</Field>
          {objective === "target_apogee" && (
            <Field label="Apogee to aim for">{(id) => <NumberField id={id} nullable value={target} meta={METRICS.apogee.meta} min={0} minExclusive placeholder="for example 300" onChange={(next) => changeStudy({ target: next })} />}</Field>
          )}
          <p className={styles.hint}>{METRICS[OBJECTIVES[objective].metric].hint}.</p>
        </div>
      </Part>
      <Part id="limits" title="Limits" summary={on.map((l) => `${l.kind.label} ${metricText(l.kind.metric, l.value, 3)}`).join(", ") || "none"}>
        <Limits limits={limits} set={settings.limits} />
      </Part>
      <Part id="flight" title="Flight" summary={weatherText(conditions.environment)}>
        <Flight setup={setup} />
      </Part>
      <Part id="effort" title="How long" summary={`at most ${plural(settings.population * settings.iterations, "design")}`}>
        <Effort settings={settings} />
        <Field label="Name" className={styles.name}>{(id) => <TextField id={id} value={name} placeholder={setup.suggestion} onChange={(next) => changeStudy({ name: next })} />}</Field>
      </Part>
      <Part id="earlier" title="Earlier studies" summary={String(studies.length)}>
        <div className={styles.earlier}>
          <RunList kind="optimize" noun="study" empty="None yet. Every study is kept here with all of its designs." selected={null} main={null} result={(run: RunInfo) => summaryText(run.summary)} />
        </div>
      </Part>
    </div>
  );
}

function Limits({ limits, set }: { limits: readonly Limit[]; set: StudySettings["limits"] }) {
  const row = ({ kind: { key, metric, side, label, hint }, on, value }: Limit) => {
    const change = (changes: Partial<Pick<Limit, "on" | "value">>) => changeStudy({ limits: { ...set, [key]: { on, value, ...changes } } });
    const name = `${label}, ${sideText(side)}`;
    return (
      <div key={key} className={styles.limit}>
        <span {...tip(hint)}>
          <Checkbox label={name} checked={on} onChange={(next) => change({ on: next })} />
        </span>
        {on && <NumberField size="sm" aria-label={name} nullable value={value} meta={METRICS[metric].meta} digits={3} invalid={value === null} onChange={(next) => change({ value: next })} />}
      </div>
    );
  };
  const more = limits.slice(COMMON_LIMITS);
  const ticked = more.filter((l) => l.on).length;
  return (
    <div>
      {limits.slice(0, COMMON_LIMITS).map(row)}
      <Block title="More" quiet meta={ticked > 0 ? `${ticked} ticked` : undefined} defaultOpen={ticked > 0}>
        {more.map(row)}
      </Block>
    </div>
  );
}

function Flight({ setup: { settings, conditions } }: { setup: StudySetup }) {
  return (
    <div className={styles.flight}>
      <p>
        {weatherText(conditions.environment)}. {launchText({ launch: conditions.launch } as Mission, compassPoint)}.
      </p>
      <p className={styles.hint}>{settings.conditions ? "As in the study that this one goes on from." : "As on the Fly page, but without turbulence: every design flies in the same air."}</p>
      <Button size="sm" onClick={() => (settings.conditions ? changeStudy({ conditions: null }) : navigate("fly"))}>
        {settings.conditions ? "Take those of the Fly page" : "Change them there"}
      </Button>
    </div>
  );
}

function Effort({ settings: { population, iterations } }: { settings: StudySettings }) {
  const designs = population * iterations;
  const guess = guessText(usePace("optimize", (run) => ({ each: runDuration(run)! / Number(run.summary.designs), rest: 0 })), designs);
  return (
    <>
      <div className={styles.effort}>
        <Field label="Designs per round">{(id) => <NumberField id={id} value={population} integer min={4} max={200} onChange={(next) => next !== null && changeStudy({ population: next })} />}</Field>
        <Field label="Rounds, at most">{(id) => <NumberField id={id} value={iterations} integer min={1} max={1000} onChange={(next) => next !== null && changeStudy({ iterations: next })} />}</Field>
      </div>
      <p className={styles.hint}>
        At most {plural(designs, "design")}{guess && `, ${guess} going by the last study`}. It ends earlier when nothing better is to be found.
      </p>
    </>
  );
}
