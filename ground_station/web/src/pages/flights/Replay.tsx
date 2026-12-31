import { useMemo, useState, type KeyboardEvent } from "react";
import { ChartSync } from "@studio/charts/sync";
import { cx } from "@studio/lib/dom";
import { formatFixed } from "@studio/lib/format";
import { PlaybackBar, usePlayback, usePlaybackState, type Playback } from "@studio/playback";
import { CloseIcon, IconButton, Notice, Readout, ReadoutRow, Segmented, SplitPane, tip, useCommands } from "@studio/ui";
import type { FlightInfo } from "@/api/types";
import { useFlightRow } from "@/domain/flight";
import { show } from "@/domain/format";
import { FlightChart, type Beside } from "@/domain/LiveChart";
import { NozzlePad } from "@/domain/NozzlePad";
import { PHASES, phaseOf } from "@/domain/phases";
import { RocketView } from "@/domain/RocketView";
import { Timeline } from "@/domain/Timeline";
import { limitsFor, plansFor } from "./charts";
import { figuresOf, type Facts, type NozzleUse } from "./figures";
import styles from "./flights.module.css";
import { partsOf, type Flown, type Part } from "./legs";
import { Notes } from "./Notes";
import { full } from "./words";

/** A flight that is on screen. */
export interface Shown {
  name: string;
  color: string;
  flown: Flown;
  facts: Facts;
}

interface ReplayProps {
  info: FlightInfo;
  main: Shown;
  /** Another flight in the same charts, its launch at the same place. */
  other: Shown | null;
  onStopComparing: () => void;
  onNotes: () => void;
}

/** Steps of the arrow keys, s. */
const STEP = 0.1;

/** One flight in numbers, in three dimensions and in charts, all at the same moment. */
export function Replay({ info, main, other, onStopComparing, onNotes }: ReplayProps) {
  const { flown, facts } = main;
  const parts = useMemo(() => partsOf(flown), [flown]);
  const [chosen, setChosen] = useState<Part>("flight");
  const part = parts.find((p) => p.value === chosen) ?? parts.at(-1)!;
  const playback = usePlayback(...part.range);
  const [sync] = useState(() => new ChartSync());
  const choose = (next: Part) => {
    sync.setRange(null);
    setChosen(next);
  };
  /** Shows more of the flight when the moment is not in the part on screen. */
  const go = (time: number) => {
    if (time < part.range[0] || time > part.range[1]) {
      choose("all");
      playback.setRange(...parts.at(-1)!.range);
    }
    playback.seek(time);
  };
  const jump = (by: 1 | -1) => {
    const times = flown.phases.map((p) => p.t);
    const next = by > 0 ? times.find((t) => t > playback.time + 0.02) : times.findLast((t) => t < playback.time - 0.02);
    if (next !== undefined) go(next);
  };
  useCommands([
    { id: "flights.back", section: "Playback", title: "A tenth of a second back", keys: "arrowleft", run: () => playback.seek(playback.time - STEP) },
    { id: "flights.on", section: "Playback", title: "A tenth of a second on", keys: "arrowright", run: () => playback.seek(playback.time + STEP) },
    { id: "flights.phaseBack", section: "Playback", title: "To the phase before", keys: "shift+arrowleft", run: () => jump(-1) },
    { id: "flights.phaseOn", section: "Playback", title: "To the next phase", keys: "shift+arrowright", run: () => jump(1) },
  ]);
  /** Studio leaves Space to whatever has the focus and a role. A chart that was clicked has both, and nothing to press. */
  const onChartKey = (event: KeyboardEvent) => {
    if (event.key !== " " || !(event.target as Element).matches('[role="img"]')) return;
    event.preventDefault();
    playback.toggle();
  };
  const marks = useMemo(
    () => flown.phases.filter((p) => p.phase !== "IDLE" && p.t >= part.range[0] && p.t <= part.range[1]).map((p) => ({ time: p.t, name: PHASES[p.phase].word })),
    [flown, part],
  );
  return (
    // A recording is not old when the link is.
    <div className={styles.replay} data-recorded>
      {other ? <Comparison main={main} other={other} onStop={onStopComparing} /> : <Headline main={main} />}
      <div className={styles.replayBody}>
        <SplitPane id="flights.charts" fixed="second" size={Math.round(innerWidth * 0.48)} min={300} max={1400}>
          <SplitPane id="flights.notes" direction="column" fixed="second" size={innerHeight < 800 ? 96 : 150} min={72} max={420}>
            <div className={styles.stage}>
              <div className={styles.scene}>
                <RocketView source={{ flight: flown.rows, playback }}>
                  <Moment flown={flown} playback={playback} nozzle={facts.nozzle} />
                </RocketView>
              </div>
              <div className={styles.transport}>
                <PlaybackBar playback={playback} events={marks} />
              </div>
              <PlayedTimeline flown={flown} playback={playback} onPick={go} />
            </div>
            <div className={styles.beneath}>
              {info.problems.map((problem) => (
                <Notice key={problem} tone="warn">
                  {full(problem)}
                </Notice>
              ))}
              <Notes flight={info} onSaved={onNotes} />
            </div>
          </SplitPane>
          <div className={styles.charts} onKeyDown={onChartKey}>
            <header>
              <h2 className="section">Charts</h2>
              {parts.length > 1 && <Segmented label="Part of the flight" size="sm" options={parts} value={part.value} onChange={choose} />}
            </header>
            <Charts main={main} other={other} playback={playback} sync={sync} span={part.range} />
          </div>
        </SplitPane>
      </div>
    </div>
  );
}

interface ChartsProps {
  main: Shown;
  other: Shown | null;
  playback: Playback;
  sync: ChartSync;
  span: [number, number];
}

function Charts({ main: { name, color, flown, facts }, other, playback, sync, span }: ChartsProps) {
  const comparing = other !== null;
  const plans = useMemo(
    () => plansFor((column) => flown.rows.column(column) !== null, comparing ? { name, color } : null).map((plan) => ({ ...plan, limits: limitsFor(plan, facts.nozzle) })),
    [flown, facts, comparing, name, color],
  );
  const beside = useMemo((): Beside | null => other && { flight: other.flown.rows, label: other.name, color: other.color }, [other]);
  return (
    <div className={styles.chartList} style={{ gridTemplateRows: `repeat(${plans.length}, minmax(min-content, 1fr))` }}>
      {plans.map(({ id, title, lines, least, limits }, i) => (
        <FlightChart
          key={id} title={title} lines={lines} least={least} limits={limits} flight={flown.rows} beside={beside} height="fill" span={span} sync={sync} playback={playback}
          phases={flown.phases} phaseNames={i === 0} xLabel={flown.launched ? "Time since launch (s)" : "Time (s)"}
        />
      ))}
    </div>
  );
}

/** The numbers and the nozzle at the time of the playback, laid over the picture. */
function Moment({ flown, playback, nozzle }: { flown: Flown; playback: Playback; nozzle: NozzleUse | null }) {
  const now = useFlightRow(flown.rows, playback, (at) => ({
    phase: phaseOf(at("phase")), altitude: at("altitude"), climb: at("climb"), tilt: at("tilt"),
    gimbal: [at("gimbal_x"), at("gimbal_y")] as [number, number], lean: [at("lean_x"), at("lean_y")] as [number, number],
  }));
  const known = Number.isFinite(now.tilt);
  return (
    <>
      <dl className={styles.hud}>
        <div>
          <dt>{now.phase ? PHASES[now.phase].word : "Nothing heard"}</dt>
          <dd>
            <Clock playback={playback} />
          </dd>
        </div>
        <div>
          <dt>Altitude</dt>
          <dd>{show(now.altitude, "altitude")}</dd>
        </div>
        <div>
          <dt>Climb</dt>
          <dd>{show(now.climb, "climb")}</dd>
        </div>
        <div>
          <dt>Tilt</dt>
          <dd>{show(now.tilt, "angle")}</dd>
        </div>
      </dl>
      <div className={styles.pad}>
        <NozzlePad
          command={known ? now.gimbal : null} lean={known ? now.lean : null}
          limit={nozzle?.limit ?? Math.max(5, Math.ceil(nozzle?.largest ?? 0))} round={nozzle?.round}
        />
      </div>
    </>
  );
}

function Clock({ playback }: { playback: Playback }) {
  const time = usePlaybackState(playback, (s) => formatFixed(s.time, 2));
  return <>{time} s</>;
}

function PlayedTimeline({ flown, playback, onPick }: { flown: Flown; playback: Playback; onPick: (t: number) => void }) {
  // Only what changes the phase renders: the time at which the present one began.
  const at = usePlaybackState(playback, (s) => flown.phases.findLast((p) => p.t <= s.time + 1e-6)?.t ?? null);
  return <Timeline className={styles.timeline} phases={flown.phases} at={at} onPick={onPick} />;
}

function Headline({ main: { flown, facts } }: { main: Shown }) {
  const figures = useMemo(() => figuresOf(flown, facts), [flown, facts]);
  return (
    <div className={styles.headline}>
      <ReadoutRow>
        {figures.map(({ id, label, value, unit, beside, hint, status }) => (
          <Readout key={id} label={label} value={value} unit={unit} delta={beside} hint={hint} status={status} />
        ))}
      </ReadoutRow>
    </div>
  );
}

/** The numbers of both flights below each other. */
function Comparison({ main, other, onStop }: { main: Shown; other: Shown; onStop: () => void }) {
  const rows = [main, other].map((flight) => ({ ...flight, figures: figuresOf(flight.flown, flight.facts) }));
  return (
    <div className={styles.comparison}>
      <table>
        <thead>
          <tr>
            <th scope="col">Flight</th>
            {rows[0]!.figures.map((f) => (
              <th key={f.id} scope="col" className={styles.right} {...tip(f.hint)}>
                {f.label}
              </th>
            ))}
            <th aria-label="Stop comparing" />
          </tr>
        </thead>
        <tbody>
          {rows.map(({ name, color, figures }, i) => (
            <tr key={color}>
              <th scope="row">
                <span className={styles.key} style={{ background: color }} />
                <span className="truncate" {...tip(name)}>
                  {name}
                </span>
              </th>
              {figures.map((f) => (
                <td key={f.id} className={cx("num", styles.right)}>
                  {f.value} <span className="dim">{f.unit}</span>
                </td>
              ))}
              <td>{i > 0 && <IconButton icon={CloseIcon} size="sm" label="Stop comparing" onClick={onStop} />}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
