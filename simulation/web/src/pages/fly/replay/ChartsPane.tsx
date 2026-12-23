import { useMemo, useRef, useState, type ReactNode } from "react";
import type { ChannelInfo } from "../../../api/types";
import { LineChart, useChartSync, type Marker } from "../../../charts";
import type { Playback } from "../../../playback";
import { Button, Checkbox, ChevronDownIcon, EmptyState, Popover } from "../../../ui";
import styles from "../fly.module.css";
import { usePage } from "../page";
import { channelGroups, limitsFor, plansFor, seriesFor, type Drawn } from "./charts";
import { gimbalLimit, type FlightFacts, type Flown } from "./facts";
import type { LogEntry } from "./log";

interface ChartsPaneProps {
  flown: Flown;
  facts: FlightFacts;
  /** The flight on screen first. */
  flights: readonly Drawn[];
  channels: Record<string, ChannelInfo>;
  log: readonly LogEntry[];
  playback: Playback;
  /** Part of the flight that is shown, s. */
  range: [number, number];
  /** Next to the title. */
  children?: ReactNode;
}

/** Events that divide a flight into its parts. */
const DIVIDING = new Set(["rail_exit", "burnout", "separation", "apogee", "deploy"]);

/** Time histories below each other, on the clock of the 3D view. */
export function ChartsPane({ flown, facts, flights, channels, log, playback, range, children }: ChartsPaneProps) {
  const sync = useChartSync();
  const kind = facts.steered ? "steered" : "passive";
  const chosen = usePage((s) => s.charts[kind]);
  const comparing = flights.length > 1;
  const recorded = useMemo(() => new Set(flights.flatMap((f) => f.flight.channels)), [flights]);
  const plans = useMemo(() => plansFor(chosen, channels, recorded, comparing), [chosen, channels, recorded, comparing]);
  const charts = useMemo(() => {
    const limit = gimbalLimit(flown.vehicle);
    return plans.map((plan) => ({ ...plan, series: seriesFor(plan, flights, channels), limits: limitsFor(plan.channels[0]!, { limit, largest: facts.nozzle?.largest ?? 0, steered: facts.steered }) }));
  }, [plans, flights, channels, flown, facts]);
  const markers = useMemo((): Marker[] => log.filter((e) => DIVIDING.has(e.id.split(" ")[0]!)).map((e) => ({ x: e.time, label: SHORT[e.id.split(" ")[0]!]! })), [log]);
  const unnamed = useMemo(() => markers.map((m) => ({ ...m, label: "" })), [markers]);
  const setCharts = (names: string[]) => usePage.setState((s) => ({ charts: { ...s.charts, [kind]: names } }));
  return (
    <div className={styles.charts}>
      <header className={styles.chartsHead}>
        <h2 className="section">Charts</h2>
        {children}
        <ChannelPicker groups={channelGroups(channels, recorded)} chosen={chosen} onChange={setCharts} />
      </header>
      {charts.length === 0 ? (
        <EmptyState title="No channel is chosen">Pick some at the top to see them over time.</EmptyState>
      ) : (
        <div className={styles.chartList} style={{ gridTemplateRows: `repeat(${charts.length}, minmax(min-content, 1fr))` }}>
          {charts.map(({ id, title, series, limits }, i) => (
            <LineChart key={id} title={title} height="fill" x={flown.flight.time} xLabel="Time (s)" series={series} limits={limits} markers={i === 0 ? markers : unnamed} xRange={range} sync={sync} playback={playback} compactLegend={comparing} />
          ))}
        </div>
      )}
    </div>
  );
}

const SHORT: Record<string, string> = { rail_exit: "off rail or rod", burnout: "burnout", separation: "separation", apogee: "apogee", deploy: "chute" };

interface ChannelPickerProps {
  groups: [string, { name: string; label: string }[]][];
  chosen: readonly string[];
  onChange: (names: string[]) => void;
}

/** Everything that was recorded, to tick. */
function ChannelPicker({ groups, chosen, onChange }: ChannelPickerProps) {
  const button = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  return (
    <>
      <Button ref={button} size="sm" variant="quiet" aria-haspopup="dialog" aria-expanded={open} onClick={() => setOpen(!open)}>
        Channels
        <ChevronDownIcon size={14} />
      </Button>
      {open && (
        <Popover anchor={button.current} align="end" onClose={() => setOpen(false)} className={styles.picker}>
          <div role="group" aria-label="Channels with a chart">
            {groups.map(([group, members]) => (
              <fieldset key={group}>
                <legend className="section">{group}</legend>
                {members.map(({ name, label }) => (
                  <Checkbox key={name} label={label} checked={chosen.includes(name)} onChange={(on) => onChange(on ? [...chosen, name] : chosen.filter((c) => c !== name))} />
                ))}
              </fieldset>
            ))}
          </div>
        </Popover>
      )}
    </>
  );
}
