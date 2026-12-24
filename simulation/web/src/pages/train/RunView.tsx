import { useEffect, useMemo, useState, type ReactNode } from "react";
import type { RunInfo } from "../../api/types";
import { href, navigate, useQueryParam } from "../../app/router";
import { MAIN_COLOR, OTHER_COLORS, useOverlay } from "../../domain/overlay";
import { RunProgress } from "../../domain/RunProgress";
import type { Slots } from "../../domain/slots";
import { cx } from "../../lib/dom";
import { sentence } from "../../lib/format";
import { PlaybackBar, usePlayback, type Playback } from "../../playback";
import { useSchemas } from "../../state/catalog";
import { usePrefetchedSnapshot, useSnapshot } from "../../state/flights";
import { isActive, useMetrics, useRun, useRunLog, useRunsStore, useSnapshotList } from "../../state/runs";
import { useRunVehicle } from "../../state/vehicle";
import { Button, EmptyState, ErrorIcon, Notice, PlayIcon, Readout, ReadoutRow, SplitPane, TabPanel, Tabs, TrainIcon, useCommands } from "../../ui";
import { evaluationsOf, resultOf, trainingOf, type Training } from "./data";
import { headlineOf } from "./figures";
import { crowdOf, type Crowd } from "./gym/crowd";
import { useCursor } from "./gym/cursor";
import { Flights, type Other } from "./gym/Flights";
import { shapeOf } from "./gym/shape";
import { Stage } from "./gym/Stage";
import { Strip } from "./gym/Strip";
import { nextOf, useTour } from "./gym/tour";
import { Head } from "./Head";
import { Comparison, type Compared } from "./learning/Comparison";
import type { Axis } from "./learning/curves";
import { Learning } from "./learning/Learning";
import { Record } from "./learning/Record";
import { PolicyView } from "./policy/PolicyView";
import styles from "./train.module.css";

/** A training: its flights as a crowd in the air, how it learned, and what came out. */
export function RunView({ id }: { id: string }) {
  const { info, detail, error } = useRun(id);
  const training = useMemo(() => trainingOf(detail?.config), [detail === null]);
  // Details stay in the cache when a run is deleted; the list knows.
  const listed = useRunsStore((s) => s.runs.some((r) => r.id === id));
  const [seen, setSeen] = useState(listed);
  if (listed && !seen) setSeen(true);
  const back = <Button onClick={() => navigate("train")}>Set up a training</Button>;
  if (seen && !listed) return <EmptyState icon={TrainIcon} title="This training was deleted" actions={back} />;
  if (info && info.kind !== "train") {
    return (
      <EmptyState icon={TrainIcon} title={`${info.name} is not a training`}>
        <a href={href("runs", [id])}>Look at it among the runs</a>
      </EmptyState>
    );
  }
  if (!info || !training) {
    return (
      <EmptyState icon={error ? ErrorIcon : undefined} title={error ? "This training cannot be shown" : "Loading the training"} actions={error && back}>
        {error && sentence(error.message)}
      </EmptyState>
    );
  }
  return <TrainingRun key={id} info={info} training={training} />;
}

// --- what others are compared with ------------------------------------------------------------------------

function useSlot(slots: Slots, index: number): Compared[] {
  const id = slots[index] || null;
  const { info, detail } = useRun(id);
  const { table } = useMetrics(id);
  const training = useMemo(() => trainingOf(detail?.config), [id, detail === null]);
  return useMemo(() => (id && info ? [{ id, name: info.name, color: OTHER_COLORS[index]!, table, info, training }] : []), [id, info, table, training, index]);
}

/** Trainings picked for comparison. Hooks have to be called equally often, hence one call per slot. */
function useCompared(slots: Slots): Compared[] {
  const found = [useSlot(slots, 0), useSlot(slots, 1), useSlot(slots, 2), useSlot(slots, 3), useSlot(slots, 4)];
  return useMemo(() => found.flat(), found);
}

// --- one training -------------------------------------------------------------------------------------------

type TabId = "learning" | "flights" | "policy" | "log";

/** Seconds that are shown after the last rocket is done: the lost ones fall, and those that were held coast. */
const CODA = 0.6;
/** A burn takes a few seconds, which is too short to see anything at the speed it happens. A tour through the training is long enough. */
const SLOW = 0.5;
const TOUR = 1;

function TrainingRun({ info, training }: { info: RunInfo; training: Training }) {
  const { id } = info;
  const { table, loaded } = useMetrics(id);
  const { rows: log } = useRunLog(id);
  const { data: schemas } = useSchemas();
  const recorded = useSnapshotList(id);
  const [at, setAt] = useQueryParam<string>("at", "");
  const [rocket, setRocket] = useQueryParam<string>("rocket", "");
  const [tab, setTab] = useQueryParam<TabId | "">("view", "");
  const [axis, setAxis] = useState<Axis>("env_steps");
  const { slots, lay } = useOverlay();
  const others = useCompared(slots).filter((o) => o.id !== id);
  const active = isActive(info);
  const landing = training.task.type === "landing";
  const result = resultOf(info);
  const best = result.best?.iteration ?? null;

  const evaluations = useMemo(() => evaluationsOf(table), [table]);
  const flown = useMemo(() => evaluations.filter((e) => recorded.includes(e.iteration)), [evaluations, recorded]);
  const iterations = useMemo(() => flown.map((e) => e.iteration), [flown]);
  const newest = iterations.at(-1) ?? null;
  // Until somebody chooses another one: the newest while it learns, then the best.
  const usual = !active && best !== null && iterations.includes(best) ? best : newest;
  const shown = at !== "" && iterations.includes(Number(at)) ? Number(at) : usual;
  const show = (iteration: number) => setAt(active && iteration === newest ? "" : String(iteration));

  const flights = useSnapshot(id, shown);
  usePrefetchedSnapshot(id, nextOf(iterations, shown));
  const crowd = useMemo(() => (flights.data ? crowdOf(flights.data.snapshot) : null), [flights.data]);
  const playback = useGymClock(crowd);
  const cursor = useCursor(iterations, shown, show);
  const tour = useTour(playback, iterations, { shown, chosen: at !== "", ready: flights.data !== null && flights.data.iteration === shown, show });
  useEffect(() => playback.setPace(() => (tour.touring ? TOUR : SLOW)), [playback, tour.touring]);
  const selected = crowd && rocket !== "" && Number(rocket) < crowd.count ? Number(rocket) : null;
  const select = (n: number | null) => {
    setRocket(n === null ? "" : String(n));
    if (n !== null && selected === null) setTab("flights");
  };
  useCommands([
    { id: "train.crowd", section: "Train", title: "Back to the crowd", keys: "escape", disabled: selected === null, run: () => select(null) },
    { id: "train.tour", section: "Train", title: tour.touring ? "Stop the tour of the training" : "Watch it learn", icon: PlayIcon, disabled: iterations.length < 2, run: tour.toggle },
  ]);
  const same = useSameRocket(id, selected, shown, iterations, best);
  const { mesh, analysis, error: shapeError } = useRunVehicle(training.vehicle);
  const shape = useMemo(() => (mesh && analysis ? shapeOf(training.vehicle, mesh, analysis) : null), [training, mesh, analysis]);

  const main: Compared = useMemo(() => ({ id, name: info.name, color: MAIN_COLOR, table, info, training }), [id, info, table, training]);
  const period = 1 / training.vehicle.avionics.control_rate;
  const speed = table.rows.at(-1)?.steps_per_second;
  const figures = headlineOf(info, { landing, period, iterations: training.iterations, speed: active && typeof speed === "number" ? speed : null });
  const current: TabId = tab || (info.status === "failed" && evaluations.length === 0 ? "log" : "learning");
  const content: Record<TabId, () => ReactNode> = {
    learning: () => <Learning loaded={loaded} run={main} result={result} algorithm={training.algorithm.type} landing={landing} others={others} axis={axis} onAxis={setAxis} cursor={cursor} />,
    flights: () => (crowd ? <Flights crowd={crowd} playback={playback} selected={selected} onSelect={select} others={same} /> : <EmptyState title={loaded && flown.length === 0 ? "No flights yet" : "Loading the flights"} />),
    policy: () => <PolicyView loaded={loaded} run={info} training={training} evaluations={{ "best.pt": evaluations.find((e) => e.iteration === best) ?? null, "last.pt": evaluations.at(-1) ?? null }} crowd={crowd} playback={playback} />,
    log: () => <Record loaded={loaded} evaluations={evaluations} best={best} shown={shown} onShow={show} log={log} live={active} landing={landing} />,
  };
  const narrow = innerWidth < 1180;
  return (
    <div className={styles.run}>
      <Head info={info} training={training} />
      {active && (
        <div className={styles.progress}>
          <RunProgress run={info} />
        </div>
      )}
      {info.error && <Notice tone="danger" actions={current !== "log" && <Button size="sm" onClick={() => setTab("log")}>Show the log</Button>}>{sentence(info.error)}</Notice>}
      {others.length > 0 && schemas ? (
        <Comparison runs={[main, ...others]} schema={schemas.training} onRemove={(other) => lay(other, false)} />
      ) : (
        figures.length > 0 && (
          <div className={styles.headline}>
            <ReadoutRow>
              {figures.map(({ id: key, beside, ...figure }) => (
                <Readout key={key} {...figure} delta={beside} />
              ))}
            </ReadoutRow>
          </div>
        )
      )}
      <div className={styles.body}>
        <SplitPane id="train.side" fixed="second" size={Math.round(innerWidth * (narrow ? 0.36 : 0.31))} min={300} max={900}>
          <div className={styles.stage}>
            <div className={styles.view}>
              <Stage
                info={info} training={training} shape={shape} crowd={crowd} iteration={flights.data?.iteration ?? null} best={flights.data?.iteration === best} recorded={recorded.length > 0 || !loaded} error={flights.error ?? shapeError}
                playback={playback} selected={selected} onSelect={select} stale={flights.data?.iteration !== shown}
              />
            </div>
            {flown.length > 0 && (
              <>
                <div className={styles.transport}>
                  <PlaybackBar playback={playback} />
                </div>
                <Strip
                  evaluations={flown} shown={shown} best={best} expected={active ? Math.ceil(training.iterations / training.eval_every) + 1 : 0} reference={landing ? null : (result.reference?.pid.success_rate ?? null)}
                  verb={landing ? "landed" : "held"} onShow={show} touring={tour.touring} onTour={tour.toggle}
                />
              </>
            )}
          </div>
          <div className={styles.side}>
            <Tabs
              className={styles.sideTabs} label="About this training" active={current} onChange={setTab}
              tabs={[{ id: "learning", label: "Learning" }, { id: "flights", label: "Flights" }, { id: "policy", label: "Policy" }, { id: "log", label: "Log" }]}
            />
            <TabPanel label={current} className={cx(styles.sideBody, current === "log" && styles.filled)}>
              {content[current]()}
            </TabPanel>
          </div>
        </SplitPane>
      </div>
    </div>
  );
}

/** The clock of the crowd. It starts by itself when there is something to see, and goes round. */
function useGymClock(crowd: Crowd | null): Playback {
  const playback = usePlayback(0, crowd ? crowd.duration + CODA : 0);
  useEffect(() => playback.setLoop(true), [playback]);
  const [started, setStarted] = useState(false);
  useEffect(() => {
    if (!crowd || started) return;
    setStarted(true);
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) playback.play();
  }, [crowd, started, playback]);
  return playback;
}

const NOBODY: Other[] = [];

/** The rocket that is followed, under the first policy and the best one, to see what the training changed for it. */
function useSameRocket(run: string, selected: number | null, shown: number | null, iterations: readonly number[], best: number | null): Other[] {
  const wanted = (iteration: number | null | undefined) => (selected !== null && iteration != null && iteration !== shown && iterations.includes(iteration) ? iteration : null);
  const first = useSnapshot(run, wanted(iterations[0])).data;
  const top = useSnapshot(run, wanted(best)).data;
  return useMemo(() => {
    const found = [first, top].flatMap((f): Other[] => (f && f.iteration !== shown ? [{ label: f === top ? "best" : "first", crowd: crowdOf(f.snapshot) }] : []));
    return found.length > 0 ? found : NOBODY;
  }, [first, top, shown]);
}
