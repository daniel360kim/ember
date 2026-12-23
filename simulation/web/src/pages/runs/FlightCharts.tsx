import { useMemo } from "react";
import type { RunInfo } from "../../api/types";
import { channelSeries, eventMarkers, LineChart, useChartSync } from "../../charts";
import { useChannels } from "../../state/catalog";
import { useFlight } from "../../state/flights";
import { isActive } from "../../state/runs";
import { EmptyState, FlyIcon } from "../../ui";
import styles from "./runs.module.css";

/** What says most about a flight at a glance. The Fly page has everything. */
const CHARTS = ["altitude", "speed", "tilt", "gimbal", "thrust"];

/** The nominal flight of a flight run. */
export function FlightCharts({ run }: { run: RunInfo }) {
  const sync = useChartSync();
  const ready = !isActive(run) && run.status !== "failed";
  const { data: flight, error } = useFlight(ready ? run.id : null, 0, CHARTS);
  const { data: channels } = useChannels();
  const charts = useMemo(() => {
    if (!flight || !channels) return null;
    const markers = eventMarkers(flight);
    return CHARTS.map((name) => ({ name, title: channels[name]?.label ?? name, series: channelSeries(flight, channels, name), markers })).filter((c) => c.series.length > 0);
  }, [flight, channels]);
  if (!ready || error) {
    return (
      <EmptyState icon={FlyIcon} title={error ? "The flight cannot be shown" : isActive(run) ? "Still flying" : "There is no flight to show"}>
        {error ? error.message : isActive(run) ? "Time histories appear when the simulation is done." : "The log says why the simulation failed."}
      </EmptyState>
    );
  }
  if (!flight || !charts) return <EmptyState title="Loading the flight" />;
  return (
    <div className={`${styles.charts} ${styles.stack}`}>
      {charts.map(({ name, title, series, markers }) => (
        <LineChart key={name} title={title} x={flight.time} xLabel="Time (s)" series={series} markers={markers} sync={sync} height={190} />
      ))}
    </div>
  );
}
