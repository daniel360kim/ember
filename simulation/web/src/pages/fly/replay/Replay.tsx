import { useEffect, useMemo, useState, type ReactNode } from "react";
import type { Analysis } from "../../../api/types";
import { isPolar } from "../../../domain/controllers";
import { MAIN_COLOR } from "../../../domain/overlay";
import { PlaybackBar, usePlayback } from "../../../playback";
import { ColorBar } from "../../../scene";
import { useChannels, useSchemas } from "../../../state/catalog";
import type { VehicleMesh } from "../../../state/vehicle";
import { EmptyState, Segmented, Select, SplitPane } from "../../../ui";
import type { Compared } from "../data";
import styles from "../fly.module.css";
import { usePage, type CameraMode } from "../page";
import { CAMERAS } from "./cameras";
import { channelGroups, colourable, spansOf, type Drawn, type Span } from "./charts";
import { ChartsPane } from "./ChartsPane";
import { Comparison, Headline } from "./Comparison";
import { EventLog } from "./EventLog";
import { factsOf, gimbalLimit, type Flown } from "./facts";
import { FlightScene } from "./FlightScene";
import { headlineOf } from "./headline";
import { BurnPad, Hud } from "./Instruments";
import { logOf } from "./log";
import { paceOf } from "./pace";

/** Warnings of the simulator that the log has a remark about. */
const IN_THE_LOG = /^hit the ground|a thin canopy may tear/;

interface ReplayProps {
  /** Identifies the flight among all others. */
  id: string;
  name: string;
  flown: Flown;
  mesh: VehicleMesh | null;
  analysis: Analysis | null;
  others: readonly Compared[];
  onRemove: (id: string) => void;
  /** Starts by itself, for a flight that somebody has just asked for. */
  autoplay: boolean;
  /** Shown below the log. */
  children?: ReactNode;
}

/** One flight in three dimensions, in numbers, in words and in charts, all at the same moment. */
export function Replay({ id, name, flown, mesh, analysis, others, onRemove, autoplay, children }: ReplayProps) {
  const { flight } = flown;
  const { data: channels } = useChannels();
  const { data: schemas } = useSchemas();
  const facts = useMemo(() => factsOf(flown), [flown]);
  const log = useMemo(() => logOf(flown, facts), [flown, facts]);
  const figures = useMemo(() => headlineOf(flown, facts), [flown, facts]);
  const spans = useMemo(() => spansOf(flight, facts), [flight, facts]);
  const chosen = usePage((s) => s.span);
  const quantity = usePage((s) => s.colour);
  /** As far as this flight had to be shown to get to where it is played. */
  const [reached, setReached] = useState<Span | null>(null);
  // Steering is a matter of the burn, and stability one of the climb. What follows would press the curves flat.
  const span = spans.find((s) => s.value === (reached ?? chosen ?? (facts.steered ? "burn" : "climb"))) ?? spans.at(-1)!;
  // A new flight is played from the pad to the landing, and the charts show more of it as it goes on.
  const [touring, setTouring] = useState(autoplay);
  const playback = usePlayback(...(touring ? spans.at(-1)! : span).range);
  useEffect(() => playback.setPace(paceOf(flight, facts)), [playback, flight, facts]);
  useEffect(() => {
    if (autoplay && !matchMedia("(prefers-reduced-motion: reduce)").matches) playback.play();
  }, [autoplay, playback]);
  useEffect(
    () => (touring ? playback.onTime((time) => time > span.range[1] && setReached(spans.find((s) => time <= s.range[1])?.value ?? "all")) : undefined),
    [touring, playback, span, spans],
  );
  const choose = (value: Span) => {
    setTouring(false);
    setReached(null);
    usePage.setState({ span: value });
  };

  const drawn = useMemo((): Drawn[] => [{ id, name, flight, color: MAIN_COLOR }, ...others], [id, name, flight, others]);
  const comparing = others.length > 0;
  const go = (time: number) => {
    if (time > span.range[1]) {
      setReached("all");
      playback.setRange(...spans.at(-1)!.range);
    }
    playback.pause();
    playback.seek(time);
  };
  const marks = useMemo(() => log.map((entry) => ({ time: entry.time, name: entry.title })).filter((m) => touring || m.time <= span.range[1]), [log, span, touring]);
  const limit = gimbalLimit(flown.vehicle);
  const narrow = innerWidth < 1180;
  return (
    <div className={styles.replay}>
      {comparing && schemas ? <Comparison main={{ name, color: MAIN_COLOR, flown, figures }} others={others} schema={schemas.mission} onRemove={onRemove} /> : <Headline figures={figures} />}
      <div className={styles.replayBody}>
        <SplitPane id="fly.charts" fixed="second" size={Math.round(innerWidth * (narrow ? 0.34 : 0.31))} min={280} max={900}>
          <SplitPane id="fly.log" direction="column" fixed="second" size={narrow ? 190 : 236} min={96} max={520}>
            <div className={styles.stage}>
              <div className={styles.view}>
                {mesh && analysis ? (
                  <FlightScene id={id} flown={flown} facts={facts} log={log} mesh={mesh} analysis={analysis} playback={playback} others={others} color={comparing ? MAIN_COLOR : null} quantity={quantity} tools={<Cameras />}>
                    {(scale) => (
                      <>
                        <Hud flight={flight} playback={playback} facts={facts} />
                        {facts.steered && limit !== null && <BurnPad flight={flight} playback={playback} limit={limit} round={isPolar(flown.vehicle)} until={facts.burnout ?? flight.duration} />}
                        {scale && channels && (
                          <div className={styles.colour}>
                            <Colour flown={flown} channels={channels} value={quantity} />
                            <ColorBar flat scale={scale} label="" unit={unitOf(channels[quantity])} />
                          </div>
                        )}
                      </>
                    )}
                  </FlightScene>
                ) : (
                  <EmptyState title="Loading the vehicle" />
                )}
              </div>
              <div className={styles.transport}>
                <PlaybackBar playback={playback} events={marks} />
              </div>
            </div>
            <EventLog log={log} playback={playback} onGo={go} warnings={flight.warnings.filter((w) => !IN_THE_LOG.test(w))}>
              {children}
            </EventLog>
          </SplitPane>
          {channels ? (
            <ChartsPane flown={flown} facts={facts} flights={drawn} channels={channels} log={log} playback={playback} range={span.range}>
              {spans.length > 1 && <Segmented label="Part of the flight" size="sm" options={spans} value={span.value} onChange={choose} />}
            </ChartsPane>
          ) : (
            <EmptyState title="Loading the channels" />
          )}
        </SplitPane>
      </div>
    </div>
  );
}

function Cameras() {
  const camera = usePage((s) => s.camera);
  return <Segmented label="Camera" size="sm" options={CAMERAS} value={camera} onChange={(next: CameraMode) => usePage.setState({ camera: next })} />;
}

type Channels = NonNullable<ReturnType<typeof useChannels>["data"]>;

const unitOf = (channel: Channels[string] | undefined) => (channel ? { unit: channel.unit, ...(channel.display_unit && { display_unit: channel.display_unit, display_scale: channel.display_scale }) } : {});

/** Which quantity colours the path. */
function Colour({ flown, channels, value }: { flown: Flown; channels: Channels; value: string }) {
  const options = channelGroups(channels, new Set(flown.flight.channels.filter(colourable))).flatMap(([group, members]) => members.map(({ name, label }) => ({ value: name, label, group })));
  return <Select size="sm" aria-label="Quantity that colours the path" options={options} value={value} onChange={(name) => usePage.setState({ colour: name })} />;
}
