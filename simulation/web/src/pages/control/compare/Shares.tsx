import { useMemo } from "react";
import { LineChart, type LineSeries } from "../../../charts";
import { formatNumber } from "../../../lib/format";
import { angleOf, type Comparison } from "./comparison";
import { ANGLES, cumulative, type Ranked } from "./ranking";

const PERCENT = { unit: "", display_unit: "%", display_scale: 100 };
const NONE: number[] = [];
const WHOLE: [number, number] = [0, 1];

/** How many flights have less tilt than any given one. It is read where the best controller has nineteen of twenty. */
export function Shares({ comparison, all }: { comparison: Comparison; all: readonly Ranked[] }) {
  const angle = angleOf(comparison.measures);
  const { range, read, markers } = useMemo(() => {
    const p95 = all.map(({ contender }) => contender.numbers[`${angle}_rms_deg`]?.p95 ?? 0);
    const read = p95[0]!;
    // One hopeless flight would press all others against the axis.
    const range: [number, number] = [0, 1.25 * Math.max(...p95) || 1];
    return { range, read, markers: [{ x: read, label: `${formatNumber(read, 2)}°` }] };
  }, [all]);
  const series = useMemo(
    () => all.map(({ contender: { name }, color }): LineSeries => ({ id: name, label: name, ...cumulative(comparison.results[name]![`${angle}_rms_deg`]!, range[1]), unit: PERCENT, color })),
    [comparison, all, range],
  );
  return <LineChart title={`Flights with less RMS ${ANGLES[angle]}`} height="fill" x={NONE} xLabel={`RMS ${ANGLES[angle]} (°)`} xRange={range} yRange={WHOLE} series={series} markers={markers} readAt={read} compactLegend />;
}
