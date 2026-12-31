import { useMemo, useState } from "react";
import type { LineSeries } from "@studio/charts/data";
import { LineChart } from "@studio/charts/LineChart";
import type { Limit } from "@studio/charts/look";
import { useChartSync } from "@studio/charts/sync";
import { equal } from "@studio/lib/equal";
import { SERIES, theme } from "@studio/lib/theme";
import { NumberField } from "@studio/ui";
import type { Gains, Mount } from "@/api/types";
import { nozzleAngle, tiltsFor } from "./controller";
import type { Axes } from "./edit";
import styles from "./gains.module.css";

/** The largest tilt in the picture, and the one for which the legend has the values, deg. */
const MOST = 20;
const READ_AT = 5;
const DEGREES = { unit: "deg" };
const RATE = 20;
const COLORS = { still: SERIES[0], out: SERIES[1], back: SERIES[2], before: theme.textDim } as const;

interface PictureProps {
  board: Axes | null;
  wanted: Axes | null;
  mount: Pick<Mount, "kind" | "limit">;
  linked: boolean;
}

/** What the controller makes of a tilt, worked out with the formula of the firmware. It is no flight. */
export function Picture({ board, wanted, mount, linked }: PictureProps) {
  const [rate, setRate] = useState(RATE);
  const sync = useChartSync();
  const { limit } = mount;
  return (
    <section className={styles.picture} aria-label="What the gains do">
      <div className={styles.about}>
        <h3>What the nozzle does</h3>
        <p>
          How far it turns against a tilt. Where a line is flat, the nozzle is at its limit and cannot do more. What <span className="num">ki</span> adds comes on top.
          {mount.kind === "polar" && ` In a polar mount both axes together stay within ${limit}°.`}
        </p>
        <label className={styles.rate}>
          <span>While turning at</span>
          <NumberField value={rate} onChange={(next) => next !== null && setRate(next)} meta={{ unit: "deg/s" }} min={0} max={500} aria-label="Turn rate" />
        </label>
        <p>The numbers in the picture are for {READ_AT}° of tilt, or for where you point.</p>
        <p>Whether the rocket flies well with them is a question for Ember Studio, on its Control page.</p>
      </div>
      {wanted ? (
        (linked ? (["x"] as const) : (["x", "y"] as const)).map((axis) => (
          <div key={axis} className={linked ? styles.wide : undefined}>
            <Curves
              title={linked ? "Nozzle, both axes" : `Nozzle, ${axis.toUpperCase()}`} gains={wanted[axis]} rate={rate} limit={limit} sync={sync}
              before={board && !equal(board[axis], wanted[axis]) ? board[axis] : null}
            />
          </div>
        ))
      ) : (
        <p className={styles.wide}>The gains have not been read from the board yet.</p>
      )}
    </section>
  );
}

interface CurvesProps {
  title: string;
  gains: Gains;
  /** What the board has, when it is something else. */
  before: Gains | null;
  rate: number;
  limit: number;
  sync: ReturnType<typeof useChartSync>;
}

function Curves({ title, gains, before, rate, limit, sync }: CurvesProps) {
  const { tilts, series } = useMemo(() => {
    const still = { id: "still", label: "Not turning", rate: 0 } as const;
    const lines = rate > 0 ? ([{ id: "out", label: "Leaning further", rate }, still, { id: "back", label: "Coming back", rate: -rate }] as const) : [still];
    const tilts = tiltsFor([...lines.map((l) => ({ gains, rate: l.rate })), ...(before ? [{ gains: before, rate: 0 }] : [])], limit, MOST);
    const curve = (of: Gains, r: number) => tilts.map((tilt) => Math.round(100 * nozzleAngle(of, tilt, r, limit)) / 100);
    const series = lines.map((l): LineSeries => ({ id: l.id, label: l.label, y: curve(gains, l.rate), unit: DEGREES, color: COLORS[l.id] }));
    // Only one of the board, or the picture becomes a tangle.
    if (before) series.push({ id: "before", label: "Board, not turning", y: curve(before, 0), unit: DEGREES, color: COLORS.before, dashed: true });
    return { tilts, series };
  }, [gains, before, rate, limit]);
  const limits = useMemo((): Limit[] => [{ y: limit, label: `Limit ${limit}°`, side: "left" }, { y: -limit, label: `Limit ${limit}°` }], [limit]);
  return <LineChart title={title} x={tilts} xLabel="Tilt (°)" series={series} limits={limits} yRange={[-1.25 * limit, 1.25 * limit]} sync={sync} height="fill" readAt={READ_AT} />;
}
