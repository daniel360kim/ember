import { useMemo, useRef, type ReactNode } from "react";
import type { CadModel, VehicleSpec } from "../../api/specs";
import type { CadReport } from "../../api/types";
import { useSize } from "../../lib/dom";
import { formatNumber, humanize, plural, sentence } from "../../lib/format";
import { useMaterials } from "../../state/catalog";
import { Checkbox, CubeIcon, DataTable, EmptyState, Notice, NumberField, Section, Select, type Column } from "../../ui";
import { inheritedMaterial, isUsed, isWeighedElsewhere, materialName, setPart, type KnownPart } from "./cad";
import { CadFindings } from "./CadFindings";
import styles from "./design.module.css";
import { editAt, GRAMS } from "./inspector/fields";

interface CadViewProps {
  spec: VehicleSpec;
  reports: readonly (CadReport | null)[];
  /** Names of the parts of every stage, also of those left out. */
  cadParts: readonly (readonly string[])[];
  /** Another reading is under way. */
  loading: boolean;
  selected: string;
  onSelect: (path: string) => void;
}

/** The parts of every CAD model, and what the importer made of the file. */
export function CadView({ spec, reports, cadParts, loading, selected, onSelect }: CadViewProps) {
  const stages = spec.stages.flatMap((stage, i) => (stage.cad ? [{ name: stage.name, model: stage.cad, index: i, report: reports[i] ?? null }] : []));
  return (
    <div className={styles.cad}>
      {stages.map(({ name, model, index, report }) => (
        <div key={index}>
          {stages.length > 1 && <h3>{name}</h3>}
          {report ? (
            <Model path={`stages.${index}.cad`} model={model} report={report} names={cadParts[index]!} reading={loading} selected={selected} onSelect={onSelect} />
          ) : (
            <EmptyState icon={CubeIcon} title={loading ? "Reading the CAD model" : "The CAD model could not be read"}>
              {loading && "A large assembly can take a minute."}
            </EmptyState>
          )}
        </div>
      ))}
    </div>
  );
}

interface ModelProps {
  path: string;
  model: CadModel;
  report: CadReport;
  names: readonly string[];
  reading: boolean;
  selected: string;
  onSelect: (path: string) => void;
}

/** Below this width, px, the table shows only what matters most. */
const WIDE = 600;

function Model({ path, model, report, names, reading, selected, onSelect }: ModelProps) {
  const host = useRef<HTMLDivElement>(null);
  const narrow = (useSize(host)?.width ?? WIDE) < WIDE;
  const { data } = useMaterials();
  const materials = useMemo(() => (data?.materials ?? []).map((m) => ({ value: m.name, label: humanize(m.name), hint: `${m.density} kg/m³` })), [data]);
  const rows = useMemo((): KnownPart[] => names.map((name) => report.parts.find((p) => p.name === name) ?? { name }), [report, names]);
  const columns = useMemo((): Column<KnownPart>[] => {
    const nested = new Set(rows.flatMap((r) => r.inside?.[0] ?? [])).size > 1; // else every part is in the same assembly
    const set = (name: string, change: Parameters<typeof setPart>[2], field: string) => editAt(path, setPart(model, name, change), `${name}.${field}`);
    const used = (row: KnownPart) => isUsed(model, row, reading);
    const where: Column<KnownPart> = { id: "outside", header: "Where", width: "70px", hint: "Parts in the airstream shape the aerodynamics", value: (r) => (r.external === undefined ? null : r.external ? "outside" : "inside"), cell: (r) => <span className="dim">{!used(r) ? "left out" : r.external === undefined ? "" : r.external ? "outside" : "inside"}</span> };
    const volume: Column<KnownPart> = { id: "volume", header: "cm³", width: "64px", numeric: true, hint: "Volume of material", value: (r) => r.volume, cell: (r) => (r.volume ? formatNumber(r.volume * 1e6, 3) : r.volume === 0 ? "open" : "") };
    return [
      { id: "use", header: "Use", width: narrow ? "38px" : "44px", hint: "Parts left out count for neither mass nor aerodynamics", value: (r) => Number(used(r)), cell: (r) => <Stop><Checkbox hideLabel label={`Use ${r.name}`} checked={used(r)} onChange={(on) => set(r.name, { used: on }, "used")} /></Stop> },
      { id: "name", header: "Part", value: (r) => r.name, cell: (r) => <span className={used(r) ? undefined : "dim"}>{r.name}{nested && r.inside?.[0] && <span className="dim"> in {r.inside[0]}</span>}</span> },
      ...(narrow ? [] : [where]),
      {
        id: "material", header: "Material", width: narrow ? "98px" : "150px", value: (r) => r.material,
        cell: (r) => {
          const own = model.part_materials[r.name];
          if (!used(r) || r.name in model.part_masses || isWeighedElsewhere(model, r)) return null;
          const options = [{ value: "", label: humanize(inheritedMaterial(model, r)), hint: "not set for this part" }, ...materials];
          return <Stop fill><Select size="sm" aria-label={`Material of ${r.name}`} options={options} value={own === undefined ? "" : materialName(own)} onChange={(m) => set(r.name, { material: m || null }, "material")} /></Stop>;
        },
      },
      ...(narrow ? [] : [volume]),
      { id: "mass", header: "Mass, g", width: narrow ? "64px" : "72px", numeric: true, value: (r) => r.mass, cell: (r) => (r.mass === undefined ? "" : formatNumber(r.mass * 1000, 3)) },
      {
        id: "weighed", header: "Weighed", width: narrow ? "84px" : "118px", value: (r) => model.part_masses[r.name],
        cell: (r) => used(r) && <Stop fill><NumberField size="sm" nullable min={0} aria-label={`Weighed mass of ${r.name}`} value={model.part_masses[r.name] ?? null} meta={GRAMS} placeholder={isWeighedElsewhere(model, r) ? formatNumber(r.mass! * 1000, 3) : narrow ? "auto" : "computed"} onChange={(mass) => set(r.name, { mass }, "mass")} /></Stop>,
      },
    ];
  }, [path, model, materials, rows, reading, narrow]);
  const total = report.parts.reduce((sum, p) => sum + p.mass, 0);
  return (
    <>
      {report.warnings.map((warning) => (
        <Notice key={warning} tone="warn">
          {sentence(warning)}
        </Notice>
      ))}
      <Section title="Parts" meta={`${plural(report.parts.length, "part")}, ${formatNumber(total * 1000, 4)} g${reading ? ", updating" : ""}`}>
        <div ref={host} style={{ height: Math.min(420, 30 + 32 * rows.length) }}>
          <DataTable label="Parts of the CAD model" columns={columns} rows={rows} rowKey={(r) => r.name} rowHeight={32} selected={selected.startsWith(`${path}.parts.`) ? selected.slice(path.length + 7) : null} onSelect={(name) => onSelect(`${path}.parts.${name}`)} />
        </div>
      </Section>
      <Section title="What was detected">
        <CadFindings findings={report.findings} />
      </Section>
    </>
  );
}

/** Controls in a row that can be clicked. */
const Stop = ({ fill, children }: { fill?: boolean; children: ReactNode }) => (
  <span className={styles.controls} data-fill={fill} onClick={(event) => event.stopPropagation()}>
    {children}
  </span>
);
