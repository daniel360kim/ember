import { useEffect, useMemo, useState, type ReactNode } from "react";
import type { RunInfo } from "../../api/types";
import { href, navigate, useQueryParam } from "../../app/router";
import { MAIN_COLOR, OTHER_COLORS, useOverlay } from "../../domain/overlay";
import { RunStatusLabel } from "../../domain/run";
import { RunProgress } from "../../domain/RunProgress";
import type { Slots } from "../../domain/slots";
import { cx } from "../../lib/dom";
import { sentence } from "../../lib/format";
import { PlaybackBar, usePlayback, type Playback } from "../../playback";
import { useSchemas } from "../../state/catalog";
import { isActive, useMetrics, useRun, useRunLog, useRunsStore, useSnapshotList } from "../../state/runs";
import { useRunVehicle } from "../../state/vehicle";
import {
  Button, EmptyState, ErrorIcon, FlyIcon, IconButton, Menu, MoreIcon, Notice, PlayIcon, Readout, ReadoutRow, RunsIcon, SlidersIcon, SplitPane, StopIcon, TabPanel, Tabs, TrainIcon, TrashIcon, useCommands, type MenuEntry,
} from "../../ui";
import { deleteTraining, flyPolicy, resumeTraining, stopTraining } from "./actions";
import { evaluationsOf, hasBudgetLeft, resultOf, trainingOf, useFlights, usePrefetch, type Training } from "./data";
import { headlineOf } from "./figures";
import { crowdOf, type Crowd } from "./gym/crowd";
import { useCursor } from "./gym/cursor";
import { Flights, type Other } from "./gym/Flights";
import { Gym } from "./gym/Gym";
import { restingCrowd } from "./gym/resting";
import { shapeOf, type Shape } from "./gym/shape";
import { Strip } from "./gym/Strip";
import { nextOf, useTour } from "./gym/tour";
import { Comparison, type Compared } from "./learning/Comparison";
import type { Axis } from "./learning/curves";
import { Learning } from "./learning/Learning";
import { Record } from "./learning/Record";
import { startFrom, usePage, withoutVehicle } from "./page";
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
/** A burn takes a few seconds, which is too short to see anything at the speed it happens. */
const SLOW = 0.5;

function TrainingRun({ info, training }: { info: RunInfo; training: Training }) {
  const { id } = info;
  const { table } = useMetrics(id);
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

  const flights = useFlights(id, shown);
  usePrefetch(id, nextOf(iterations, shown));
  const crowd = useMemo(() => (flights.data ? crowdOf(flights.data.snapshot) : null), [flights.data]);
  const playback = useGymClock(crowd);
  const cursor = useCursor(iterations, shown, show);
  const tour = useTour(playback, iterations, { shown, chosen: at !== "", ready: flights.data !== null && flights.data.iteration === shown, show });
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
  const figures = headlineOf(info, { landing, period, iterations: training.iterations });
  const current: TabId = tab || (info.status === "failed" && evaluations.length === 0 ? "log" : "learning");
  const content: Record<TabId, () => ReactNode> = {
    learning: () => <Learning run={main} result={result} algorithm={training.algorithm.type} landing={landing} others={others} axis={axis} onAxis={setAxis} cursor={cursor} />,
    flights: () => (crowd ? <Flights crowd={crowd} playback={playback} selected={selected} onSelect={select} others={same} /> : <EmptyState title="No flights yet" />),
    policy: () => <PolicyView run={info} training={training} evaluations={{ "best.pt": evaluations.find((e) => e.iteration === best) ?? null, "last.pt": evaluations.at(-1) ?? null }} crowd={crowd} playback={playback} />,
    log: () => <Record evaluations={evaluations} best={best} shown={shown} onShow={show} log={log} live={active} landing={landing} />,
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
              {shape && crowd && flights.data ? (
                <Gym crowd={crowd} iteration={flights.data.iteration} best={flights.data.iteration === best} shape={shape} playback={playback} selected={selected} onSelect={select} stale={flights.data.iteration !== shown} />
              ) : (
                <NotYet info={info} training={training} shape={shape} error={flights.error ?? shapeError} playback={playback} evaluated={evaluations.length > 0} />
              )}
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
  useEffect(() => {
    playback.setPace(() => SLOW);
    playback.setLoop(true);
  }, [playback]);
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
  const first = useFlights(run, wanted(iterations[0])).data;
  const top = useFlights(run, wanted(best)).data;
  return useMemo(() => {
    const found = [first, top].flatMap((f): Other[] => (f && f.iteration !== shown ? [{ label: `iteration ${f.iteration}${f === top ? ", best" : ""}`, crowd: crowdOf(f.snapshot) }] : []));
    return found.length > 0 ? found : NOBODY;
  }, [first, top, shown]);
}

// --- while there are no flights ------------------------------------------------------------------------------

interface NotYetProps {
  info: RunInfo;
  training: Training;
  shape: Shape | null;
  error: Error | null;
  playback: Playback;
  /** There are results, only no flights. */
  evaluated: boolean;
}

/** The rockets wait on their pads for the first evaluation, or the reason why there is nothing to see. */
function NotYet({ info, training, shape, error, playback, evaluated }: NotYetProps) {
  const count = Math.min(training.snapshot_envs, training.eval_episodes);
  const crowd = useMemo(() => (shape ? restingCrowd(count, shape.build.cg(0)) : null), [count, shape]);
  if (error) return <EmptyState icon={ErrorIcon} title="The flights cannot be shown">{sentence(error.message)}</EmptyState>;
  if (count === 0) return <EmptyState icon={TrainIcon} title="No flights were recorded">The number of rockets in the gym was set to 0 for this training.</EmptyState>;
  if (!isActive(info) && !evaluated) {
    return <EmptyState icon={info.status === "failed" ? ErrorIcon : TrainIcon} title={info.status === "failed" ? "It failed before the first evaluation" : "Stopped before the first evaluation"} />;
  }
  if (!crowd || !shape) return <EmptyState title="Loading the vehicle" />;
  return (
    <Gym crowd={crowd} iteration={null} best={false} shape={shape} playback={playback} selected={null} onSelect={() => {}} stale={false} />
  );
}

// --- its head --------------------------------------------------------------------------------------------------

function Head({ info, training }: { info: RunInfo; training: Training }) {
  const result = resultOf(info);
  const [busy, setBusy] = useState(false);
  const active = isActive(info);
  const unfinished = (info.status === "stopped" || info.status === "failed") && result.best !== undefined && hasBudgetLeft(training, result);
  const settings = (from: string | null) => {
    const { init_from: before, ...own } = withoutVehicle(training);
    startFrom({ preset: null, name: info.name, training: { ...own, init_from: from ?? before, name: "" } });
    usePage.setState({ pane: "setup", paneShown: true });
  };
  const fly = async () => {
    setBusy(true);
    await flyPolicy(info, training, "best.pt", 1);
    setBusy(false);
  };
  const items: MenuEntry[] = [
    { label: "Use these settings", icon: SlidersIcon, onSelect: () => settings(null) },
    { label: "Go on from its best policy", icon: TrainIcon, disabled: !result.best, onSelect: () => settings(info.id) },
    { label: "Settings and files", icon: RunsIcon, onSelect: () => navigate("runs", [info.id]) },
    "separator",
    { label: "Delete", icon: TrashIcon, danger: true, disabled: active, onSelect: () => void deleteTraining(info) },
  ];
  return (
    <header className={styles.head}>
      <h2 className="truncate">{info.name}</h2>
      <RunStatusLabel run={info} />
      <div className={styles.headActions}>
        {active && (
          <Button size="sm" variant="danger" icon={StopIcon} onClick={() => void stopTraining(info)}>
            {info.status === "stopping" ? "Stop at once" : "Stop"}
          </Button>
        )}
        {unfinished && (
          <Button size="sm" icon={PlayIcon} onClick={() => void resumeTraining(info)}>
            Continue
          </Button>
        )}
        {result.best && training.task.type === "ascent" && (
          <Button size="sm" icon={FlyIcon} busy={busy} onClick={() => void fly()}>
            Fly the best policy
          </Button>
        )}
        <Menu align="end" trigger={<IconButton icon={MoreIcon} label="More actions" size="sm" />} items={items} />
      </div>
    </header>
  );
}

