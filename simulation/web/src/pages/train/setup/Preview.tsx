import { useMemo, type KeyboardEvent, type ReactNode } from "react";
import type { VehicleSpec } from "../../../api/specs";
import type { JsonSchema, TrainingCheck } from "../../../api/types";
import { href } from "../../../app/router";
import { costText, percentText } from "../../../domain/training";
import { cx } from "../../../lib/dom";
import { formatDuration, formatNumber, plural } from "../../../lib/format";
import { usePlayback } from "../../../playback";
import { useVehicle, useVehicleMesh } from "../../../state/vehicle";
import { EmptyState, Notice, Readout, ReadoutRow, tip } from "../../../ui";
import { useExperience, type Experience } from "../data";
import { Gym } from "../gym/Gym";
import { restingCrowd } from "../gym/resting";
import { shapeOf } from "../gym/shape";
import { NetworkFacts } from "../NetworkFacts";
import styles from "../train.module.css";
import { stepsParts } from "../words";
import { AdviceNotice } from "./AdviceNotice";
import { ALGORITHM_TYPES, ALGORITHMS, type AlgorithmType } from "./algorithms";
import { totalSteps, withAlgorithm, type Advice, type TrainingSetup } from "./training";

interface PreviewProps {
  schema: JsonSchema;
  vehicle: VehicleSpec;
  training: TrainingSetup;
  /** What the setup started from. */
  usual: TrainingSetup;
  onChange: (training: TrainingSetup) => void;
  check: TrainingCheck | null;
  /** Why there is no check. */
  problem: string | null;
  advice: Advice | null;
}

/** What is about to be trained: the field of rockets, the choice of the algorithm, the network and the price. */
export function Preview({ schema, vehicle, training, usual, onChange, check, problem, advice }: PreviewProps) {
  const experience = useExperience(vehicle.name, training.task.type);
  return (
    <div className={styles.preview}>
      <Field vehicle={vehicle} count={Math.min(MOST, training.num_envs)}>
        <Sentence training={training} vehicle={vehicle} check={check} />
      </Field>
      <section>
        <h2 className="section">Algorithm</h2>
        <AlgorithmPicker value={training.algorithm.type} onChange={(type) => onChange(withAlgorithm(schema, training, usual, type))} experience={experience} landing={training.task.type === "landing"} />
        {advice && <AdviceNotice advice={advice} training={training} onChange={onChange} />}
      </section>
      <div className={cx("panes", styles.price)}>
        <section>
          <h2 className="section">Policy</h2>
          {check ? <NetworkFacts check={check} network={training.policy} /> : problem ? <Notice tone="danger">{problem}</Notice> : <p className="dim">Working out its size</p>}
        </section>
        <section>
          <h2 className="section">Budget</h2>
          {check ? <Price training={training} check={check} experience={experience[training.algorithm.type]} /> : <p className="dim">{problem ? "Nothing can be flown like this" : "Working out how much will be flown"}</p>}
        </section>
      </div>
    </div>
  );
}

// --- the field -----------------------------------------------------------------------------------------------

/** Rockets that are drawn; more could not be told apart. */
const MOST = 1024;

function Field({ vehicle, count, children }: { vehicle: VehicleSpec; count: number; children: ReactNode }) {
  const analysis = useVehicle((s) => s.analysis);
  const { mesh, error } = useVehicleMesh();
  const playback = usePlayback(0, 1);
  const shape = useMemo(() => (mesh && analysis ? shapeOf(vehicle, mesh, analysis) : null), [vehicle, mesh, analysis]);
  const crowd = useMemo(() => (shape ? restingCrowd(count, shape.build.cg(0)) : null), [count, shape]);
  return (
    <div className={styles.field}>
      {shape && crowd ? <Gym crowd={crowd} iteration={null} best={false} shape={shape} playback={playback} selected={null} onSelect={() => {}} stale={false} /> : <EmptyState title={error ? "The shape could not be drawn" : "Loading the vehicle"}>{error}</EmptyState>}
      {children}
    </div>
  );
}

/** What will happen, in a sentence. */
function Sentence({ training, vehicle, check }: { training: TrainingSetup; vehicle: VehicleSpec; check: TrainingCheck | null }) {
  const { task, num_envs: rockets, policy } = training;
  const network = policy.type === "linear" ? "a linear policy" : check ? `a network with ${check.weights.toLocaleString("en-US")} weights` : "a network";
  return (
    <p className={styles.sentence}>
      {plural(rockets, "rocket")} fly at once, and {network} learns to {task.type === "landing" ? `bring ${vehicle.name} down softly on its motor` : `keep ${vehicle.name} upright until its motor has burnt out`}.
    </p>
  );
}

// --- the algorithms -----------------------------------------------------------------------------------------------

interface AlgorithmPickerProps {
  value: AlgorithmType;
  onChange: (type: AlgorithmType) => void;
  experience: Partial<Record<AlgorithmType, Experience>>;
  landing: boolean;
}

/** The algorithms next to each other: what they learn from, what they cost, and how they did here. */
function AlgorithmPicker({ value, onChange, experience, landing }: AlgorithmPickerProps) {
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[event.key];
    if (!step) return;
    event.preventDefault();
    const next = (ALGORITHM_TYPES.indexOf(value) + step + ALGORITHM_TYPES.length) % ALGORITHM_TYPES.length;
    onChange(ALGORITHM_TYPES[next]!);
    event.currentTarget.querySelectorAll<HTMLElement>("[role=radio]")[next]!.focus();
  };
  return (
    <div>
      <div className={styles.algorithmHead} aria-hidden>
        <span />
        <span />
        <span>Learns from</span>
        <span>Gets into trouble when</span>
        <span>Flights it takes</span>
        <span>Best here</span>
      </div>
      <div role="radiogroup" aria-label="Algorithm" onKeyDown={onKeyDown}>
        {ALGORITHM_TYPES.map((type) => {
          const { name, title, uses, fails, flights, effort } = ALGORITHMS[type];
          const known = experience[type];
          return (
            <div key={type} className={styles.algorithm} data-chosen={type === value || undefined} onClick={() => onChange(type)}>
              <button type="button" role="radio" aria-checked={type === value} aria-label={`${name}, ${title}`} tabIndex={type === value ? 0 : -1} className={styles.radio} />
              <span className={styles.algorithmName}>
                <strong>{name}</strong>
                <span className="dim">{title}</span>
              </span>
              <span>{uses}</span>
              <span className="dim">{fails}</span>
              <span className={styles.effort}>
                <span aria-hidden>
                  {[1, 2, 3, 4, 5].map((i) => (
                    <i key={i} data-on={i <= effort || undefined} />
                  ))}
                </span>
                {flights}
              </span>
              <span className={styles.best}>
                {known ? (
                  <a href={href("train", [known.info.id])} onClick={(event) => event.stopPropagation()} {...tip(`${known.info.name}: ${formatNumber(known.best.cost, 3)}, the PID ${formatNumber(known.pid.cost, 3)} on the same flights`)}>
                    <span>
                      <span className="num">{percentText(known.best.success_rate)} %</span> {landing ? "landed" : "held"}
                    </span>
                    <span className="dim">{costText(known.best.cost, known.pid.cost)}</span>
                  </a>
                ) : (
                  <span className="dim">not tried yet</span>
                )}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

// --- the price ---------------------------------------------------------------------------------------------------------

/** How much will be flown, and how long that takes if it goes as fast as the last time. */
function Price({ training, check, experience }: { training: TrainingSetup; check: TrainingCheck; experience: Experience | undefined }) {
  const steps = totalSteps(training, check.episode.steps);
  const { env_steps: flown = 0, minutes = 0 } = (experience?.info.summary ?? {}) as { env_steps?: number; minutes?: number };
  const seconds = flown > 0 && minutes > 0 ? (60 * minutes * steps) / flown : null;
  const limit = training.max_minutes === null ? null : 60 * training.max_minutes;
  const evaluations = Math.ceil(training.iterations / training.eval_every) + 1;
  return (
    <>
      <ReadoutRow className={styles.costs}>
        <Readout size="sm" label="At most" value={stepsParts(steps)[0]} unit={stepsParts(steps)[1]} hint="Control steps of all rockets together" />
        <Readout size="sm" label="Of flight" value={formatDuration(steps * check.period)} hint="How long one rocket would have to fly for that" />
        <Readout size="sm" label="Takes about" value={formatDuration(limit !== null && (seconds === null || limit < seconds) ? limit : seconds)} hint={seconds === null ? "Nobody knows until this algorithm has run here once" : `As fast as ${experience!.info.name}`} />
      </ReadoutRow>
      <p className={styles.hint}>
        Tested {evaluations} times on the same {plural(training.eval_episodes, "flight")}, next to the unguided rocket and the PID. {training.snapshot_envs === 0 ? "None of them is recorded, so there will be nothing to watch." : `${Math.min(training.snapshot_envs, training.eval_episodes)} of them are recorded to be watched.`}
      </p>
    </>
  );
}
