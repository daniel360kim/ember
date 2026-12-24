import { useMemo } from "react";
import { LineChart, type LineSeries } from "../../../charts";
import type { Contender } from "../compare/comparison";

const DEGREES = { unit: "deg" };
const NONE: number[] = [];
const FROM_ZERO: [number, null] = [0, null];

interface TiltBandsProps {
  contenders: readonly { contender: Contender; label: string; color: string }[];
  /** Shades the middle nine tenths of the flights. With more than two controllers that gets crowded, and a dashed line has to do. */
  bands: boolean;
}

/** Tilt over the burn, or the error if they shall lean: the median of all flights, and how far the others are from it. */
export function TiltBands({ contenders, bands }: TiltBandsProps) {
  const series = useMemo(
    () =>
      contenders.flatMap(({ contender: { name, tilt, error }, label, color }): LineSeries[] => {
        const { time: x, p5, p50, p95 } = tilt ?? error ?? {};
        if (!x) return [];
        if (bands) return [{ id: name, label, x, y: p50!, unit: DEGREES, color, band: { low: p5!, high: p95!, label: "" } }];
        return [{ id: name, label, x, y: p50!, unit: DEGREES, color }, { id: `${name} worst`, label: `${label}, 95 %`, x, y: p95!, unit: DEGREES, color, dashed: true, behind: name }];
      }),
    [contenders, bands],
  );
  const angle = contenders.some(({ contender }) => contender.error) ? "Attitude error" : "Tilt";
  return <LineChart title={`${angle}, median and ${bands ? "5 to 95" : "95"} %`} height="fill" x={NONE} xLabel="Time (s)" series={series} yRange={FROM_ZERO} />;
}
