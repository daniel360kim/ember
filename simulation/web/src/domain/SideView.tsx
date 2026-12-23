import { useMemo, useRef } from "react";
import type { Analysis } from "../api/types";
import { cx, useSize } from "../lib/dom";
import { formatNumber } from "../lib/format";
import type { VehicleMesh } from "../state/vehicle";
import { tip } from "../ui";
import { outlinesOf, type Outline } from "./outline";
import styles from "./sideview.module.css";

interface SideViewProps {
  mesh: VehicleMesh;
  analysis: Analysis | null;
  selected?: string | null;
  onSelect?: (name: string) => void;
}

const MARGIN = { left: 14, right: 22, top: 26, bottom: 40 };

/** Rocket in side view, nose to the left, with its inside, centre of gravity and centre of pressure. */
export function SideView({ mesh, analysis, selected, onSelect }: SideViewProps) {
  const host = useRef<HTMLDivElement>(null);
  const size = useSize(host);
  const parts = useMemo(() => mesh.components.map((c) => ({ ...c, outlines: outlinesOf(c.vertices, c.faces) })).filter((p) => p.outlines.length > 0), [mesh]);
  return (
    <div ref={host} className={styles.view}>
      {size && size.width > 0 && parts.length > 0 && <Drawing {...size} parts={parts} analysis={analysis} selected={selected} onSelect={onSelect} />}
    </div>
  );
}

type Part = VehicleMesh["components"][number] & { outlines: Outline[] };

function Drawing({ width, height, parts, analysis, selected, onSelect }: { width: number; height: number; parts: Part[] } & Omit<SideViewProps, "mesh">) {
  const pieces = parts.flatMap((p) => p.outlines);
  const tail = Math.min(...pieces.map((o) => o.z[0]!));
  const nose = Math.max(...pieces.map((o) => o.z.at(-1)!));
  const reach = Math.max(...pieces.flatMap((o) => [Math.max(...o.top), -Math.min(...o.bottom)]), 1e-6);
  const scale = Math.min((width - MARGIN.left - MARGIN.right) / (nose - tail), (height - MARGIN.top - MARGIN.bottom) / (2 * reach));
  const left = MARGIN.left + (width - MARGIN.left - MARGIN.right - (nose - tail) * scale) / 2;
  const middle = MARGIN.top + (height - MARGIN.top - MARGIN.bottom) / 2;
  const x = (station: number) => left + (nose - station) * scale;

  const path = ({ z, top, bottom }: Outline) => {
    const edge = (heights: number[]) => z.map((s, i) => `${x(s).toFixed(2)},${(middle - heights[i]! * scale).toFixed(2)}`);
    return `M${edge(top).join("L")}L${edge(bottom).reverse().join("L")}Z`;
  };
  // Fins lie behind the body, and the inside is drawn over both.
  const layer = (p: Part) => (p.internal ? 2 : p.type === "fin_set" ? 0 : 1);
  const masses = new Map(analysis?.items.map((i) => [i.name, i.mass]));
  return (
    <svg width={width} height={height} role="img" aria-label="Side view of the vehicle with its centres of gravity and pressure">
      {parts
        .toSorted((a, b) => layer(a) - layer(b))
        .map((p) => {
          const mass = masses.get(p.name);
          return (
            <path
              key={p.name}
              d={p.outlines.map(path).join("")}
              className={cx(styles.part, p.internal ? styles.inside : styles.shell, p.name === selected && styles.chosen, onSelect && styles.clickable)}
              style={p.internal ? { fill: p.color } : undefined}
              onClick={onSelect && (() => onSelect(p.name))}
              {...tip(mass === undefined ? p.name : `${p.name}, ${formatNumber(mass * 1000, 3)} g`)}
            />
          );
        })}
      <Ruler tail={tail} nose={nose} x={x} y={middle + reach * scale + 10} />
      {analysis && <Marks analysis={analysis} x={x} y={middle} edge={middle - reach * scale - 6} />}
    </svg>
  );
}

/** Closer together than this, px, the two labels point away from each other. */
const LABEL_WIDTH = 92;

function Marks({ analysis: { cg, cp }, x, y, edge }: { analysis: Analysis; x: (station: number) => number; y: number; edge: number }) {
  const gap = cp === null ? Infinity : x(cp) - x(cg.loaded);
  const [left, right] = Math.abs(gap) < LABEL_WIDTH ? (["end", "start"] as const) : (["middle", "middle"] as const);
  const common = { y, edge };
  return (
    <>
      <Mark {...common} kind="cg" at={x(cg.loaded)} station={cg.loaded} anchor={gap >= 0 ? left : right} hint="Centre of gravity with full motors, from the tail" />
      {cp !== null && <Mark {...common} kind="cp" at={x(cp)} station={cp} anchor={gap >= 0 ? right : left} hint="Centre of pressure at small angles of attack, from the tail" />}
    </>
  );
}

interface MarkProps {
  kind: "cg" | "cp";
  at: number;
  y: number;
  /** Upper end of the pointer line. */
  edge: number;
  station: number;
  anchor: "start" | "middle" | "end";
  hint: string;
}

function Mark({ kind, at, y, edge, station, anchor, hint }: MarkProps) {
  return (
    <g className={cx(styles.mark, kind === "cp" && styles.cp)} {...tip(hint)}>
      <line x1={at} x2={at} y1={edge} y2={y - 6} />
      <circle className={styles.symbol} cx={at} cy={y} r={6} />
      {kind === "cg" ? (
        <path className={styles.symbolFill} d={`M${at},${y}V${y - 6}A6,6 0 0 1 ${at + 6},${y}ZM${at},${y}V${y + 6}A6,6 0 0 1 ${at - 6},${y}Z`} />
      ) : (
        <circle className={styles.symbolFill} cx={at} cy={y} r={2} />
      )}
      <text x={at} y={edge - 4} textAnchor={anchor}>
        <tspan>{kind.toUpperCase()}</tspan> {formatNumber(station * 1000, 4)} mm
      </text>
    </g>
  );
}

/** Stations from the tail, in millimetres. */
function Ruler({ tail, nose, x, y }: { tail: number; nose: number; x: (station: number) => number; y: number }) {
  const span = nose - tail;
  const step = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5].find((s) => span / s <= 9) ?? 10;
  const ticks = Array.from({ length: Math.floor(nose / step + 1e-6) + 1 }, (_, i) => i * step);
  return (
    <g className={styles.axis}>
      <line x1={x(nose)} x2={x(tail)} y1={y} y2={y} />
      {ticks.map((t) => (
        <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={y} y2={y + 4} />
          <text x={x(t)} y={y + 15} textAnchor="middle">
            {formatNumber(t * 1000)}
          </text>
        </g>
      ))}
    </g>
  );
}
