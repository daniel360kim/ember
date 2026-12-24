import { useMemo } from "react";
import type { LoopSweep } from "../../../api/types";
import { LineChart, useChartSync, type Limit, type LineSeries, type Marker } from "../../../charts";
import { MARGINS } from "../../../domain/margins";
import type { Playback } from "../../../playback";
import { theme } from "../../../lib/theme";
import type { AnalysedLoop, Drawn } from "../data";

interface MarginChartsProps {
  /** That of the present controller first. */
  loops: readonly AnalysedLoop[];
  /** The instant looked at closely. */
  cursor: Playback;
}

const TIME = "Time (s)";
/** Factors on the gains; there is always more room below at the start of a burn than anybody would use. */
const FACTORS: [number, number] = [0.1, 6];
const TIMES = { unit: "x" };
/** Towards burnout the lower end of the range comes up to its limit. */
const GAIN_LIMITS: Limit[] = [{ y: 2, label: "good, ×2" }, { y: 0.5, label: "good, ×½", side: "left" }];
const FROM_ZERO: [number, null] = [0, null];
const SMALL = [MARGINS.phase, MARGINS.delay, MARGINS.disc];

/** Margins over the burn: between which factors the gains may lie, and what else the loop can take. */
export function MarginCharts({ loops, cursor }: MarginChartsProps) {
  const sync = useChartSync();
  const several = loops.length > 1;
  const { sweep: { time }, burn } = loops[0]!.analysis;
  const range = useMemo(() => loops.flatMap(({ drawn, analysis }, i) => rangeSeries(drawn, analysis.sweep, i === 0, several)), [loops, several]);
  const present = useMemo((): LineSeries => ({ id: "present", label: "present", y: time.map(() => 1), unit: TIMES, color: theme.text, ...(several && { behind: range[0]!.id }) }), [time, several, range]);
  const gains = useMemo(() => [...range, present], [range, present]);
  const others = useMemo(() => loops.flatMap(({ drawn, analysis: { sweep } }) => SMALL.map((m): LineSeries => ({ id: `${drawn.id} ${m.id}`, label: several ? drawn.name : m.label, y: sweep[m.from] as (number | null)[], unit: m.unit, color: drawn.color, x: sweep.time }))), [loops, several]);
  const limits = useMemo(() => SMALL.map((m): Limit => ({ y: m.good, unit: m.unit, label: "good" })), []);
  const markers = useMemo((): Marker[] => [{ x: burn.time[burn.thrust.indexOf(Math.max(...burn.thrust))]!, label: "thrust peak" }], [burn]);
  const unnamed = useMemo(() => markers.map((m) => ({ ...m, label: "" })), [markers]);
  return (
    <>
      <LineChart title="Stable gains" height="fill" x={time} xLabel={TIME} series={gains} yLog yRange={FACTORS} limits={GAIN_LIMITS} markers={markers} sync={sync} playback={cursor} compactLegend={several} />
      <LineChart title="Other margins" height="fill" x={time} xLabel={TIME} series={others} yRange={FROM_ZERO} limits={limits} markers={unnamed} sync={sync} playback={cursor} compactLegend={several} />
    </>
  );
}

/** The range in which a loop is stable: filled for the present gains, as two lines for the others. With several loops, only the upper ends are read off. */
function rangeSeries({ id, name, color }: Drawn, { time, least_gain: least, most_gain: most }: LoopSweep, filled: boolean, several: boolean): LineSeries[] {
  const upper = most.map((v, i) => v ?? (least[i] == null ? null : FACTORS[1]));
  const lower = least.map((v, i) => (v == null && most[i] != null ? FACTORS[0] : v && Math.max(v, FACTORS[0] / 2)));
  return [
    { id: `${id} most`, label: several ? `${name}, at most` : "at most", y: upper, x: time, unit: TIMES, color, ...(filled && { band: { low: lower, high: upper, label: "" } }) },
    { id: `${id} least`, label: several ? `${name}, at least` : "at least", y: lower, x: time, unit: TIMES, color, ...(several && { behind: `${id} most` }) },
  ];
}
