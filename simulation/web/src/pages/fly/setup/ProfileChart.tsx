import { useMemo, useRef, useState, type PointerEvent } from "react";
import type { AtmosphereProfile } from "../../../api/types";
import { airAt, compassPoint, type AirReading } from "../../../domain/weather";
import { useSize } from "../../../lib/dom";
import { formatNumber } from "../../../lib/format";
import { SERIES, theme } from "../../../lib/theme";
import styles from "../fly.module.css";

interface ProfileChartProps {
  profile: AtmosphereProfile;
  /** Height above the ground that the chart reaches, m. */
  top: number;
}

const HEIGHT = 118;
const LEFT = 40;
const GAP = 12;
const ROWS = 48;
/** Heights with an arrow for the direction of the wind, as shares of the top. */
const ARROWS = [0.1, 0.3, 0.5, 0.7, 0.9];

/** Wind, temperature and density against height, which goes up as it does outside. */
export function ProfileChart({ profile, top }: ProfileChartProps) {
  const host = useRef<HTMLDivElement>(null);
  const size = useSize(host);
  const [height, setHeight] = useState<number | null>(null);
  const rows = useMemo(() => Array.from({ length: ROWS + 1 }, (_, i) => airAt(profile, (i / ROWS) * top)), [profile, top]);
  const read = airAt(profile, height ?? Math.min(10, top));
  const onMove = (event: PointerEvent<SVGSVGElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    setHeight(Math.min(1, Math.max(0, 1 - (event.clientY - box.top - 4) / HEIGHT)) * top);
  };
  return (
    <div ref={host} className={styles.profile}>
      {size && size.width > 0 && (
        <svg width={size.width} height={HEIGHT + 8} role="img" aria-label="Wind, temperature and density against height" onPointerMove={onMove} onPointerLeave={() => setHeight(null)}>
          <Panels width={size.width} rows={rows} top={top} height={height} />
        </svg>
      )}
      <dl>
        <Reading name="Height" text={read.height < 1000 ? `${formatNumber(read.height, 3)} m` : `${formatNumber(read.height / 1000, 2)} km`} />
        <Reading name="Wind" text={`${formatNumber(read.wind, 2)} m/s ${read.wind > 0.05 ? compassPoint(read.from) : ""}`} color={SERIES[0]} />
        <Reading name="Temperature" text={`${formatNumber(read.temperature - 273.15, 3)} °C`} color={SERIES[1]} />
        <Reading name="Density" text={`${formatNumber(read.density, 3)} kg/m³`} color={SERIES[2]} />
      </dl>
    </div>
  );
}

function Reading({ name, text, color }: { name: string; text: string; color?: string }) {
  return (
    <div>
      <dt>
        {color && <span className={styles.dot} style={{ background: color }} />}
        {name}
      </dt>
      <dd className="num">{text}</dd>
    </div>
  );
}

function Panels({ width, rows, top, height }: { width: number; rows: AirReading[]; top: number; height: number | null }) {
  const each = (width - LEFT - 2 * GAP) / 3;
  const y = (h: number) => 4 + HEIGHT * (1 - h / top);
  const [unit, metres] = top < 2000 ? ["m", 1] : ["km", 1000];
  const strongest = Math.max(4, ...rows.map((r) => r.wind + r.sigma)) * 1.05;
  const span = (values: number[], least: number): [number, number] => {
    const [min, max] = [Math.min(...values), Math.max(...values)];
    const more = Math.max(0.08 * (max - min), (least - (max - min)) / 2);
    return [min - more, max + more];
  };
  const panel = (index: number, [min, max]: [number, number]) => {
    const left = LEFT + index * (each + GAP);
    return { left, x: (v: number) => left + ((v - min) / (max - min)) * each };
  };
  const wind = panel(0, [0, strongest]);
  const temperature = panel(1, span(rows.map((r) => r.temperature), 4));
  const density = panel(2, span(rows.map((r) => r.density), 0.06));
  const line = (points: [number, number][]) => points.map(([px, py], i) => `${i ? "L" : "M"}${px.toFixed(1)},${py.toFixed(1)}`).join("");
  const curve = (x: (v: number) => number, value: (r: AirReading) => number) => line(rows.map((r) => [x(value(r)), y(r.height)]));
  const gusts = `${curve(wind.x, (r) => Math.max(0, r.wind - r.sigma))}${line(rows.toReversed().map((r) => [wind.x(r.wind + r.sigma), y(r.height)])).replace("M", "L")}Z`;
  return (
    <>
      {[0, 0.5, 1].map((share) => (
        <g key={share}>
          <path d={[wind, temperature, density].map(({ left }) => `M${left},${y(share * top)}h${each}`).join("")} className={styles.profileGrid} />
          <text x={LEFT - 6} y={y(share * top) + (share === 1 ? 8 : share === 0 ? 0 : 4)} textAnchor="end" className={styles.profileTick}>
            {formatNumber((share * top) / metres)}
            {share === 1 && ` ${unit}`}
          </text>
        </g>
      ))}
      <path d={gusts} fill={SERIES[0]} opacity={0.16} />
      <path d={curve(wind.x, (r) => r.wind)} stroke={SERIES[0]} className={styles.profileLine} />
      <path d={curve(temperature.x, (r) => r.temperature)} stroke={SERIES[1]} className={styles.profileLine} />
      <path d={curve(density.x, (r) => r.density)} stroke={SERIES[2]} className={styles.profileLine} />
      {ARROWS.map((share) => {
        const { wind: speed, from } = rows[Math.round(share * ROWS)]!;
        // Seen from above with north up; it points where the air goes.
        return speed > 0.2 && <path key={share} d="M0-6V5M-2.5 2L0 6L2.5 2" transform={`translate(${wind.left + 8},${y(share * top)}) rotate(${from})`} className={styles.profileArrow} />;
      })}
      {height !== null && <path d={`M${LEFT},${y(height)}H${width}`} stroke={theme.textDim} strokeWidth={1} />}
    </>
  );
}
