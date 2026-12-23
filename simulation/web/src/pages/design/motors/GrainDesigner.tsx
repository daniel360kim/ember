import { createContext, useContext, useEffect, useMemo, useState } from "react";
import type { Grain, GrainMotor } from "../../../api/specs";
import type { FieldError, GrainMotorResult, JsonSchema, MotorCurve } from "../../../api/types";
import { ApiError, api, errorMessage, isAbort } from "../../../api/client";
import { LineChart, useChartSync, type LineSeries } from "../../../charts";
import { SchemaForm, type WidgetProps } from "../../../form";
import { useLatest } from "../../../lib/dom";
import { formatNumber, humanize, sentence } from "../../../lib/format";
import { insertAt, removeAt, setIn } from "../../../lib/path";
import { SERIES, theme } from "../../../lib/theme";
import { PlaybackBar, usePlayback } from "../../../playback";
import { Button, CopyIcon, EmptyState, Field, FlameIcon, IconButton, Notice, NumberField, PlusIcon, Readout, ReadoutRow, TrashIcon, type Tone } from "../../../ui";
import { BurnView } from "./BurnView";
import type { Rest } from "./choose";
import { GRAIN_PARAMETERS, reshaped, withAnother } from "./grain";
import { Lift } from "./MotorFacts";
import styles from "./motors.module.css";

const LEAD = ["name", "grains", "nozzle", "case_diameter", "case_length", "case_mass", "propellant"];
const LABELS = { "GrainMotor.case_mass": "Case and nozzle mass", "Grain.geometry": "Port", "Grain.core_diameter": "Core diameter", "Grain.count": "How many of these", "NozzleSpec.divergence_deg": "Half angle" };
const MILLIMETRES = { unit: "m", display_unit: "mm", display_scale: 1000 };

interface GrainDesignerProps {
  schema: JsonSchema;
  value: GrainMotor;
  onChange: (motor: GrainMotor) => void;
  /** Whether the motor as it is can be fired. */
  onState: (works: boolean) => void;
  rest: Rest | null;
  /** The motor in the mount now, to compare with. */
  current: MotorCurve | null;
}

/** A motor made of propellant, grains and nozzle, fired again after every change. */
export function GrainDesigner({ schema, value, onChange, onState, rest, current }: GrainDesignerProps) {
  const { result, motor, errors, problem, busy } = useFiring(value);
  const works = !busy && errors.length === 0 && problem === null;
  useEffect(() => onState(works), [works, onState]);
  const context = useMemo(() => ({ schema, errors, spacing: value.grain_spacing }), [schema, errors, value.grain_spacing]);
  return (
    <div className={styles.designer}>
      <div className={styles.form}>
        <FormContext value={context}>
          <SchemaForm schema={schema} model="GrainMotor" value={value} errors={errors} lead={LEAD} labels={LABELS} widgets={WIDGETS} onChange={onChange} />
        </FormContext>
      </div>
      <div className={styles.results}>
        {(problem || errors.length > 0) && (
          <div className={styles.problem}>
            <Notice tone="danger">{problem ? `${sentence(problem)}. ` : "Something is wrong on the left. "}The last motor that worked is shown.</Notice>
          </div>
        )}
        {result && motor ? <Firing motor={motor} result={result} stale={!works} rest={rest} current={current} /> : !problem && <EmptyState icon={FlameIcon} title="Firing the motor" />}
      </div>
    </div>
  );
}

// --- the form ----------------------------------------------------------------------------------

const FormContext = createContext<{ schema: JsonSchema; errors: readonly FieldError[]; spacing: number } | null>(null);

/** The stack, forward grain first. Every port shape shows the dimensions it needs. */
function Grains({ value, onChange }: WidgetProps<Grain[]>) {
  const { schema, errors, spacing } = useContext(FormContext)!;
  const set = (index: number, grain: Grain) => onChange(setIn(value, [index], grain));
  return (
    <>
      {value.map((grain, i) => (
        <div key={i} className={styles.grain}>
          {value.length > 1 && (
            <div className={styles.grainHead}>
              <span className="dim">{i === 0 ? "Foremost" : i === value.length - 1 ? "At the nozzle" : `Number ${i + 1}`}</span>
              <IconButton icon={CopyIcon} label="Duplicate" size="sm" onClick={() => onChange(insertAt(value, i + 1, grain))} />
              <IconButton icon={TrashIcon} label="Remove" size="sm" onClick={() => onChange(removeAt(value, i))} />
            </div>
          )}
          <SchemaForm
            schema={schema}
            model="Grain"
            at={`grains.${i}`}
            value={grain}
            errors={errors}
            labels={LABELS}
            choices={PORTS}
            omit={grain.geometry === "endburner" ? END_BURNER_OMIT : GRAIN_OMIT}
            onChange={(next, field) => set(i, field === "geometry" ? reshaped(next) : next)}
          />
          {Object.entries(GRAIN_PARAMETERS[grain.geometry]).map(([name, { length }]) => (
            <Field key={name} className={styles.parameter} label={humanize(name)}>
              {(id) => (
                <NumberField id={id} min={0} integer={!length} minExclusive={name !== "core_offset"} value={grain.params[name] ?? null} meta={length ? MILLIMETRES : {}} onChange={(v) => v !== null && set(i, { ...grain, params: { ...grain.params, [name]: v } })} />
              )}
            </Field>
          ))}
        </div>
      ))}
      <Button size="sm" variant="quiet" icon={PlusIcon} onClick={() => onChange(withAnother(value, spacing))}>
        Add a grain of another kind
      </Button>
    </>
  );
}

const PORTS = {
  "Grain.geometry": [
    { value: "bates", label: "BATES, round" }, { value: "star", label: "Star" }, { value: "finocyl", label: "Finocyl" }, { value: "moonburner", label: "Moon burner" },
    { value: "c_slot", label: "C-slot" }, { value: "rod_tube", label: "Rod and tube" }, { value: "endburner", label: "End burner" },
  ],
};
const GRAIN_OMIT = ["params"];
const END_BURNER_OMIT = ["params", "core_diameter", "count", "inhibited_ends"];
const WIDGETS = { "GrainMotor.grains": { component: Grains, block: true } };

// --- the test stand ---------------------------------------------------------------------------------

interface Firing {
  result: GrainMotorResult | null;
  /** What `result` was computed for. */
  motor: GrainMotor | null;
  errors: FieldError[];
  /** Why it cannot be fired, when the reason is not a field. */
  problem: string | null;
  busy: boolean;
}

const PAUSE = 220;

/** Simulates a motor shortly after it changes and keeps the last result that worked. */
function useFiring(motor: GrainMotor): Firing {
  const [state, setState] = useState<Firing>({ result: null, motor: null, errors: [], problem: null, busy: true });
  useEffect(() => {
    const request = new AbortController();
    setState((s) => ({ ...s, busy: true }));
    const timer = setTimeout(async () => {
      try {
        const result = await api.motors.simulate(motor, request.signal);
        setState({ result, motor, errors: [], problem: null, busy: false });
      } catch (error) {
        if (isAbort(error)) return;
        const errors = error instanceof ApiError ? error.errors : [];
        setState((s) => ({ ...s, errors, problem: errors.length ? null : errorMessage(error).replace(/^motor '.*?': /, ""), busy: false }));
      }
    }, PAUSE);
    return () => {
      clearTimeout(timer);
      request.abort();
    };
  }, [motor]);
  return state;
}

const PASCAL = { unit: "Pa", display_unit: "MPa", display_scale: 1e-6 };
const NEWTON = { unit: "N" };

interface FiringProps {
  motor: GrainMotor;
  result: GrainMotorResult;
  stale: boolean;
  rest: Rest | null;
  current: MotorCurve | null;
}

function Firing({ motor, result, stale, rest, current }: FiringProps) {
  const playback = usePlayback(0, result.burn_time);
  const sync = useChartSync();
  const latest = useLatest(result);
  // Starts in the middle of the burn, where there is something to see.
  useEffect(() => playback.seek(0.4 * latest.current.burn_time), [playback, latest]);
  const series = useMemo((): LineSeries[] => [
    { id: "thrust", label: "Thrust", y: result.thrust, unit: NEWTON, color: theme.ember },
    ...(current ? [{ id: "current", label: `${current.name}, now`, y: current.thrust, x: current.time, unit: NEWTON, color: theme.textDim, dashed: true }] : []),
    { id: "pressure", label: "Chamber pressure", y: result.pressure, unit: PASCAL, color: SERIES[1] },
    { id: "kn", label: "Kn, burning over throat area", y: result.kn, color: SERIES[3] },
  ], [result, current]);
  const span = useMemo((): [number, number] => [0, Math.max(result.burn_time, current?.burn_time ?? 0)], [result, current]);
  const peak = Math.max(...result.pressure);
  return (
    <>
      <ReadoutRow className={styles.figures}>
        <Readout label="Class" value={`${result.class}${formatNumber(result.average_thrust, 2)}`} stale={stale} hint="Impulse class and average thrust, as motors are named" />
        <Readout label="Impulse" value={formatNumber(result.impulse, 3)} unit="N s" stale={stale} />
        <Readout label="Burn time" value={formatNumber(result.burn_time, 3)} unit="s" stale={stale} />
        <Readout label="Pressure" value={formatNumber(peak * 1e-6, 3)} unit="MPa" stale={stale} status={pressureStatus(peak)} hint="Highest pressure in the chamber. Compare it with what the case and its closures are rated for." />
        <Readout label="Peak Kn" value={formatNumber(Math.max(...result.kn), 3)} stale={stale} />
        <Readout label="Port ratio" value={formatNumber(result.port_to_throat, 3)} stale={stale} status={result.port_to_throat !== null && result.port_to_throat < 2 ? "warn" : undefined} hint="Narrowest port over throat area at ignition. Below about 2, erosive burning raises the pressure above what is computed here." />
        <Readout label="Isp" value={formatNumber(result.specific_impulse, 3)} unit="s" stale={stale} hint="Specific impulse at sea level" />
      </ReadoutRow>
      <Lift rest={rest} motor={result} />
      <div className={styles.stand}>
        <LineChart title="Static firing" x={result.time} xLabel="Time (s)" series={series} playback={playback} sync={sync} xRange={span} yRange={FROM_ZERO} height="fill" />
        <BurnView motor={motor} result={result} playback={playback} />
      </div>
      <PlaybackBar playback={playback} />
    </>
  );
}

const FROM_ZERO: [number, null] = [0, null];

/** Hobby hardware is mostly rated for 7 to 10 MPa. */
const pressureStatus = (peak: number): Tone | undefined => (peak > 10e6 ? "danger" : peak > 7e6 ? "warn" : undefined);
