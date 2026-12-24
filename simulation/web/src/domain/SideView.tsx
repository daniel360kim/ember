import { useMemo, useRef } from "react";
import type { Analysis } from "../api/types";
import { cx, useSize } from "../lib/dom";
import { formatNumber } from "../lib/format";
import type { VehicleMesh } from "../state/vehicle";
import { tip } from "../ui";
import { outlinesOf, type Outline } from "./outline";
import styles from "./sideview.module.css";
import { spread } from "./spread";

interface SideViewProps {
  mesh: VehicleMesh;
  analysis: Analysis | null;
  selected?: string | null;
  onSelect?: (name: string) => void;
  /** Another vehicle to compare with. What looks different in it is drawn as a dashed outline, from the same tail and at a scale that suits both. */
  against?: VehicleMesh | null;
}

const MARGIN = { left: 14, right: 22, top: 32, bottom: 40 };

/** Rocket in side view, nose to the left, with its inside, centre of gravity and centre of pressure. */
export function SideView({ mesh, analysis, selected, onSelect, against = null }: SideViewProps) {
  const host = useRef<HTMLDivElement>(null);
  const size = useSize(host);
  const parts = useMemo(() => partsOf(mesh), [mesh]);
  const others = useMemo(() => (against ? partsOf(against).filter((o) => !o.internal && !parts.some((p) => p.name === o.name && sameShape(p, o))) : []), [against, parts]);
  return (
    <div ref={host} className={styles.view}>
      {size && size.width > 0 && parts.length > 0 && <Drawing {...size} parts={parts} others={others} analysis={analysis} selected={selected} onSelect={onSelect} />}
    </div>
  );
}

type Part = VehicleMesh["components"][number] & { outlines: Outline[] };

const partsOf = (mesh: VehicleMesh): Part[] => mesh.components.map((c) => ({ ...c, outlines: outlinesOf(c.vertices, c.faces) })).filter((p) => p.outlines.length > 0);

const sameShape = (a: Part, b: Part): boolean => a.vertices.length === b.vertices.length && a.vertices.every((v, i) => Math.abs(v - b.vertices[i]!) < 1e-6);

interface DrawingProps extends Omit<SideViewProps, "mesh" | "against"> {
  width: number;
  height: number;
  parts: Part[];
  /** Of the other vehicle, as far as they are different. */
  others: Part[];
}

function Drawing({ width, height, parts, others, analysis, selected, onSelect }: DrawingProps) {
  const pieces = [...parts, ...others].flatMap((p) => p.outlines);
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
      {others.length > 0 && <path d={others.flatMap((p) => p.outlines).map(path).join("")} className={styles.other} />}
      <Ruler tail={tail} nose={nose} x={x} y={middle + reach * scale + 10} />
      {analysis && <Marks analysis={analysis} x={x} y={middle} edge={middle - reach * scale - 12} width={width} />}
    </svg>
  );
}

const LABEL_WIDTH = 92;

/** Centre of gravity, centre of pressure and gimbal pivot; labels that are too close move apart. */
function Marks({ analysis: { cg, cp, steering }, x, y, edge, width }: { analysis: Analysis; x: (station: number) => number; y: number; edge: number; width: number }) {
  const marks = [
    { kind: "cg" as const, station: cg.loaded, hint: "Centre of gravity with full motors, from the tail" },
    ...(cp === null ? [] : [{ kind: "cp" as const, station: cp, hint: "Centre of pressure at small angles of attack, from the tail" }]),
    ...(steering ? [{ kind: "pivot" as const, station: steering.pivot, hint: "Where the gimbal turns the thrust, from the tail" }] : []),
  ].sort((a, b) => b.station - a.station);
  const labels = spread(marks.map((m) => x(m.station)), LABEL_WIDTH, LABEL_WIDTH / 2, width - LABEL_WIDTH / 2);
  return marks.map((mark, i) => <Mark key={mark.kind} {...mark} at={x(mark.station)} label={labels[i]!} y={y} edge={edge} />);
}

interface MarkProps {
  kind: "cg" | "cp" | "pivot";
  at: number;
  /** Middle of the label. */
  label: number;
  y: number;
  /** Upper end of the pointer line. */
  edge: number;
  station: number;
  hint: string;
}

const RADIUS = { cg: 6, cp: 6, pivot: 4 };

function Mark({ kind, at, label, y, edge, station, hint }: MarkProps) {
  const r = RADIUS[kind];
  return (
    <g className={cx(styles.mark, styles[kind])} {...tip(hint)}>
      <path className={styles.pointer} d={`M${label},${edge}L${at},${edge + 6}V${y - r}`} />
      <circle className={styles.symbol} cx={at} cy={y} r={r} />
      {kind === "cg" && <path className={styles.symbolFill} d={`M${at},${y}V${y - 6}A6,6 0 0 1 ${at + 6},${y}ZM${at},${y}V${y + 6}A6,6 0 0 1 ${at - 6},${y}Z`} />}
      {kind === "cp" && <circle className={styles.symbolFill} cx={at} cy={y} r={2} />}
      <text x={label} y={edge - 4} textAnchor="middle">
        <tspan>{kind === "pivot" ? "Pivot" : kind.toUpperCase()}</tspan> {formatNumber(station * 1000, 4)} mm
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
