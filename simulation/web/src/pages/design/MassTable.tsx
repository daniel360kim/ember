import { useMemo, useRef } from "react";
import type { VehicleSpec } from "../../api/specs";
import type { Analysis } from "../../api/types";
import { useSize } from "../../lib/dom";
import { formatNumber } from "../../lib/format";
import { setIn } from "../../lib/path";
import { useVehicle, vehicle } from "../../state/vehicle";
import { DataTable, EmptyState, MassIcon, Notice, NumberField, tip, type Column } from "../../ui";
import { setPart } from "./cad";
import styles from "./design.module.css";
import { GRAMS } from "./inspector/fields";
import { iconOf, KINDS, typeOf } from "./kinds";
import { componentAt, pathOfName, placeOf } from "./places";

interface MassTableProps {
  spec: VehicleSpec;
  analysis: Analysis | null;
  cadParts: readonly (readonly string[])[];
  selected: string;
  onSelect: (path: string) => void;
}

interface Row {
  path: string;
  name: string;
  kind: string;
  mass: number;
  share: number;
  cg: number;
  /** Entered by hand; null when it is computed, undefined for what cannot be weighed on its own. */
  weighed: number | null | undefined;
  /** By size and material, where a weighed mass took its place. */
  computed: number | null;
}

/** Below this width, px, the table shows only what matters most. */
const WIDE = 640;

/** What everything weighs and where, with the masses of the scales next to those of the calculator. */
export function MassTable({ spec, analysis, cadParts, selected, onSelect }: MassTableProps) {
  const stale = useVehicle((s) => s.analysing);
  const rows = useMemo(() => (analysis ? rowsOf(spec, analysis, cadParts) : []), [spec, analysis, cadParts]);
  const largest = Math.max(...rows.map((r) => r.share), 0);
  const host = useRef<HTMLDivElement>(null);
  const narrow = (useSize(host)?.width ?? WIDE) < WIDE;
  const columns = useMemo((): Column<Row>[] => [
    {
      id: "name", header: "Component", value: (r) => r.name,
      cell: (r) => {
        const component = componentAt(spec, r.path);
        const IconShape = component ? iconOf(component) : MassIcon;
        return (
          <span className={styles.massName}>
            <IconShape size={14} />
            <span className="truncate">{r.name}</span>
          </span>
        );
      },
    },
    ...(narrow ? [] : [{ id: "kind", header: "Type", width: "16%", value: (r: Row) => r.kind, cell: (r: Row) => <span className="dim">{r.kind}</span> }]),
    {
      id: "mass", header: "Mass, g", width: narrow ? "72px" : "112px", numeric: true, value: (r) => r.mass,
      cell: (r) => (
        <>
          {!narrow && r.computed !== null && r.computed > 0 && <span className="dim">{offset(r.mass / r.computed - 1)} </span>}
          {formatNumber(r.mass * 1000, 4)}
        </>
      ),
    },
    {
      id: "share", header: "Share", width: narrow ? "68px" : "15%", value: (r) => r.share,
      cell: (r) => (
        <span className={styles.share}>
          <span style={{ width: `${(100 * r.share) / (largest || 1)}%` }} />
          <span className="num">{formatNumber(r.share * 100, r.share < 0.1 ? 2 : 3)}%</span>
        </span>
      ),
    },
    { id: "cg", header: "CG, mm", width: "72px", numeric: true, hint: "From the tail of the vehicle", value: (r) => r.cg, cell: (r) => formatNumber(r.cg * 1000, 4) },
    {
      id: "weighed", header: "Given", width: narrow ? "112px" : "122px", value: (r) => r.weighed, hint: "Put a part on the scales and enter what they say. Blank computes the mass from size and material.",
      cell: (r) =>
        r.weighed === undefined ? null : (
          <span onClick={(event) => event.stopPropagation()}>
            <NumberField size="sm" nullable min={0} aria-label={`Given mass of ${r.name}`} value={r.weighed} meta={GRAMS} placeholder={r.weighed === null ? "computed" : undefined} onChange={(mass) => weigh(spec, r.path, mass)} />
          </span>
        ),
    },
  ], [spec, largest, narrow]);

  if (!analysis) return <EmptyState title="Adding up the masses" />;
  const { mass, cg, inertia } = analysis;
  const measured = spec.stages.filter((stage) => stage.measured);
  return (
    <div ref={host} className={styles.mass}>
      {measured.length > 0 && <Notice>Flights use the bench measurement of {measured.map((s) => s.name).join(" and ")} instead of the sum of the parts.</Notice>}
      <div className={styles.massRows}>
        <DataTable label="Mass and balance" columns={columns} rows={rows} rowKey={(r) => r.path} selected={selected} onSelect={onSelect} initialSort={{ column: "mass", descending: true }} rowHeight={30} />
      </div>
      <table className={styles.totals} data-stale={stale || undefined}>
        <thead>
          <tr>
            <th scope="col">Vehicle</th>
            <th scope="col">Mass, g</th>
            <th scope="col">CG, mm</th>
            <th scope="col" {...tip("Moment of inertia about the CG, for pitch and yaw")}>
              Pitch, kg m²
            </th>
            <th scope="col" {...tip("Moment of inertia about the long axis")}>
              Roll, kg m²
            </th>
          </tr>
        </thead>
        <tbody>
          <TotalRow label="On the pad" mass={mass.total} cg={cg.loaded} inertia={inertia.loaded} />
          <TotalRow label="Burned out" mass={mass.dry} cg={cg.empty} inertia={inertia.empty} />
        </tbody>
      </table>
    </div>
  );
}

function TotalRow({ label, mass, cg, inertia }: { label: string; mass: number; cg: number; inertia: number[] }) {
  return (
    <tr>
      <th scope="row">{label}</th>
      <td className="num">{formatNumber(mass * 1000, 4)}</td>
      <td className="num">{formatNumber(cg * 1000, 4)}</td>
      <td className="num">{formatNumber(inertia[0], 3)}</td>
      <td className="num">{formatNumber(inertia[2], 3)}</td>
    </tr>
  );
}

function rowsOf(spec: VehicleSpec, analysis: Analysis, cadParts: readonly (readonly string[])[]): Row[] {
  const total = analysis.items.reduce((sum, item) => sum + item.mass, 0) || 1;
  return analysis.items.flatMap((item) => {
    const path = pathOfName(spec, item.name, cadParts);
    if (path === null) return []; // removed since the last analysis
    const place = placeOf(path);
    const component = componentAt(spec, path);
    const weighed = place.kind === "cad_part" ? (spec.stages[place.stage]!.cad!.part_masses[place.name] ?? null) : !component || "motor" in component ? undefined : "mass" in component && component.mass_override === null ? component.mass : component.mass_override;
    const kind = place.kind === "cad_part" ? "CAD part" : component ? KINDS[typeOf(component)].label : item.kind;
    return [{ path, name: item.name, kind, mass: item.mass, share: item.mass / total, cg: item.cg, weighed, computed: item.computed }];
  });
}

/** "+12%": how far the scales are from the calculation. */
const offset = (fraction: number): string => `${fraction < 0 ? "-" : "+"}${formatNumber(Math.abs(fraction) * 100, 2)}%`;

/** Enters a weighed mass: as the mass of parts that have one, else in place of the computed one. */
function weigh(spec: VehicleSpec, path: string, mass: number | null): void {
  const { kind, stage, name } = placeOf(path);
  const group = `${path}.weighed`;
  if (kind === "cad_part") {
    vehicle.edit(setIn(spec, ["stages", stage, "cad"], setPart(spec.stages[stage]!.cad!, name, { mass })), group);
    return;
  }
  const component = componentAt(spec, path)!;
  if ("motor" in component) return;
  const own = "mass" in component && component.mass_override === null;
  if (own && mass === null) return;
  vehicle.edit(setIn(spec, [...path.split("."), own ? "mass" : "mass_override"], mass), group);
}
