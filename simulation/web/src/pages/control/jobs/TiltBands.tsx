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

/** Tilt over the burn: the median of all flights, and how far the others are from it. */
export function TiltBands({ contenders, bands }: TiltBandsProps) {
  const series = useMemo(
    () =>
      contenders.flatMap(({ contender: { name, tilt }, label, color }): LineSeries[] => {
        if (!tilt.time) return [];
        const x = tilt.time;
        if (bands) return [{ id: name, label, x, y: tilt.p50!, unit: DEGREES, color, band: { low: tilt.p5!, high: tilt.p95!, label: "" } }];
        return [{ id: name, label, x, y: tilt.p50!, unit: DEGREES, color }, { id: `${name} worst`, label: `${label}, 95 %`, x, y: tilt.p95!, unit: DEGREES, color, dashed: true, behind: name }];
      }),
    [contenders, bands],
  );
  return <LineChart title={bands ? "Tilt, median and 5 to 95 %" : "Tilt, median and 95 %"} height="fill" x={NONE} xLabel="Time (s)" series={series} yRange={FROM_ZERO} />;
}
