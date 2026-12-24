import { useMemo } from "react";
import { LineChart, ScatterChart, useChartSync, type Limit, type LineSeries, type ScatterCurve, type ScatterGroup, type Span } from "../../../charts";
import { MARGINS, toneOf } from "../../../domain/margins";
import { formatNumber } from "../../../lib/format";
import { theme } from "../../../lib/theme";
import type { AnalysedLoop } from "../data";
import { crossingsOf, responseOf, type Crossing } from "./bode";

const HZ = 2 * Math.PI;
const DECIBEL = { unit: "dB" };
const DEGREE = { unit: "deg" };
/** Hz; what is slower takes longer than a burn, and what is faster nothing of the rocket can follow. */
const BAND: [number, number] = [0.1, 20];
const rangeOf = (unit: string): [number, number] => (unit === "°" ? [-300, -90] : [-30, 40]);
/** Where the loop would keep itself going: unit gain, half a turn late. */
const CRITICAL: Limit[] = [{ y: 0, unit: DECIBEL, label: "" }, { y: -180, unit: DEGREE, label: "" }];

const TONES = { ok: theme.ok, warn: theme.warn, danger: theme.danger } as const;

/** Frequency response of the open loop with the margins drawn in. */
export function BodeChart({ loops }: { loops: readonly AnalysedLoop[] }) {
  const sync = useChartSync();
  const several = loops.length > 1;
  const responses = useMemo(() => loops.map(({ drawn, analysis }) => ({ drawn, response: responseOf(analysis) })), [loops]);
  const series = useMemo(() => {
    const line = (quantity: "gain" | "phase", unit: LineSeries["unit"]) => ({ drawn, response }: (typeof responses)[number]): LineSeries => ({
      id: `${drawn.id} ${quantity}`, label: several ? drawn.name : quantity, x: response.frequency.map((w) => w / HZ), y: response[quantity], unit, color: drawn.color,
    });
    return [...responses.map(line("gain", DECIBEL)), ...responses.map(line("phase", DEGREE))];
  }, [responses, several]);
  const { stable } = loops[0]!.analysis;
  const found = useMemo(() => crossingsOf(responses[0]!.response), [responses]);
  const spans = useMemo((): Span[] => {
    const span = (at: Crossing | null, id: "up" | "down" | "phase", margin: number): Span[] => {
      if (!at || (!stable && id !== "phase")) return [];
      const place = id === "phase" ? { from: -180, to: at.phaseDeg, unit: DEGREE, label: `${formatNumber(margin, 2)}°` } : { from: 0, to: at.gainDb, unit: DECIBEL, label: `${formatNumber(margin, 2)} dB` };
      return [{ x: at.frequency / HZ, color: TONES[toneOf(MARGINS[id], margin) as keyof typeof TONES], ...place }];
    };
    return [...span(found.up, "up", -(found.up?.gainDb ?? 0)), ...span(found.down, "down", found.down?.gainDb ?? 0), ...span(found.phase, "phase", (found.phase?.phaseDeg ?? 0) + 180)];
  }, [found, stable]);
  return (
    <LineChart
      title="Open loop" height="fill" xLog x={NONE} xLabel="Frequency (Hz)" xRange={BAND} yRange={rangeOf} series={series} limits={CRITICAL} spans={spans} sync={sync} compactLegend={several}
      readAt={found.phase && found.phase.frequency / HZ}
    />
  );
}

const NONE: number[] = [];

/** What the rocket and its nozzle do when another attitude is asked for; of several loops only the rocket. */
export function StepChart({ loops }: { loops: readonly AnalysedLoop[] }) {
  const several = loops.length > 1;
  const series = useMemo(
    () =>
      loops.flatMap(({ drawn, analysis: { step_time: x, step_tilt, step_nozzle } }): LineSeries[] => [
        { id: `${drawn.id} tilt`, label: several ? drawn.name : "Tilt", x, y: step_tilt.map((v) => v[0]), color: drawn.color },
        ...(several ? [] : [{ id: `${drawn.id} nozzle`, label: "Nozzle", x, y: step_nozzle.map((v) => v[0]), color: theme.ember }]),
      ]),
    [loops, several],
  );
  return <LineChart title="When told to turn by 1°" height="fill" x={NONE} xLabel="Time (s)" series={series} limits={ONE} compactLegend={several} />;
}

const ONE: Limit[] = [{ y: 1, label: "" }];

/** 1/s; modes that die out faster make no difference. */
const SLOW = 40;

/** Poles of the closed loop. Those on the right grow. */
export function PoleChart({ loops }: { loops: readonly AnalysedLoop[] }) {
  const groups = useMemo((): ScatterGroup[] => {
    const slow = (poles: [number, number][]) => distinct(poles.filter(([re, im]) => Math.hypot(re, im) < SLOW));
    const [first] = loops;
    const open = slow(first!.analysis.open_loop_poles);
    return [
      ...loops.slice(0, 3).map(({ drawn, analysis }) => {
        const poles = slow(analysis.closed_loop_poles);
        return { id: drawn.id, label: loops.length > 1 ? drawn.name : "With control", unnamed: loops.length > 1, x: poles.map((p) => p[0]), y: poles.map((p) => p[1]), color: drawn.color };
      }),
      { id: "open", label: "Without", x: open.map((p) => p[0]), y: open.map((p) => p[1]), color: theme.textDim, marker: "cross" as const },
    ];
  }, [loops]);
  return <ScatterChart title="Poles" height="fill" groups={groups} curves={AXIS} xLabel="Decay (1/s)" yLabel="Oscillation (rad/s)" />;
}

const AXIS: ScatterCurve[] = [{ x: [0, 0], y: [-20, 20], label: "stable to the left", dashed: true }];

/** The two axes of a round rocket have the same poles. */
function distinct(poles: [number, number][]): [number, number][] {
  return poles.filter(([re, im], i) => poles.findIndex(([a, b]) => Math.hypot(a - re, b - im) < 1e-3 * (1 + Math.hypot(re, im))) === i);
}
