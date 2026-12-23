import { useMemo, useRef, useState, type ReactNode } from "react";
import type { CadModel, VehicleSpec } from "../../../api/specs";
import type { Analysis, VehicleImport } from "../../../api/types";
import { api } from "../../../api/client";
import { SideView } from "../../../domain/SideView";
import { leaveVehicle } from "../../../domain/vehicle";
import { formatNumber, humanize, NO_VALUE, plural, sentence } from "../../../lib/format";
import { motorsOf, RocketModel, useMeshFraming, Viewer } from "../../../scene";
import { refreshVehicles, useMaterials } from "../../../state/catalog";
import { useQuery } from "../../../state/query";
import { loadMesh, useVehicle, vehicle } from "../../../state/vehicle";
import { Button, Dialog, EmptyState, Field, Notice, Section, Segmented, Select, TextField, toast } from "../../../ui";
import { asBody, CAD_UNITS, materialName, NOSE_DIRECTIONS, unitOf } from "../cad";
import { CadFindings } from "../CadFindings";
import { closeDialog } from "../design";
import styles from "./import.module.css";

type Use = "new" | "replace" | "body";

export interface Destination {
  /** Stage whose body a CAD model could replace. */
  stage: number;
  /** What to look at after a CAD model has come in: its parts still need materials or weights. */
  onSelect: (path: string) => void;
}

interface ReviewProps extends Destination {
  file: File;
  found: VehicleImport;
  onAgain: () => void;
  onConfiguration: (name: string) => void;
}

/** The last value there was, while a new one is computed. */
function useKept<T>(value: T | null): T | null {
  const last = useRef(value);
  if (value !== null) last.current = value;
  return last.current;
}

/** What was understood of a file, and what to do with it. */
export function Review({ file, found, stage, onSelect, onAgain, onConfiguration }: ReviewProps) {
  const draft = useVehicle((s) => s.draft);
  const present = useVehicle((s) => s.analysis);
  const [cad, setCad] = useState<CadModel | null>(found.spec.stages[0]?.cad ?? null);
  const [name, setName] = useState(found.spec.name);
  const [use, setUse] = useState<Use>("new");
  const [busy, setBusy] = useState(false);
  const spec = useMemo((): VehicleSpec => (cad ? { ...found.spec, stages: found.spec.stages.map((s, i) => (i === 0 ? { ...s, cad } : s)) } : found.spec), [found, cad]);
  const key = JSON.stringify(cad ?? found.spec);
  const { data: fresh, error, loading } = useQuery(`import.analysis:${key}`, () => api.vehicles.analyze(spec));
  const analysis = useKept(fresh);
  const report = useKept(useQuery(cad ? `import.cad:${key}` : null, () => api.vehicles.cad(spec, 0)).data);
  // For a CAD model the analysis repeats the warnings of the report.
  const warnings = [...new Set(cad ? (report?.warnings ?? found.warnings) : [...found.warnings, ...(analysis?.warnings ?? [])])];

  const target = draft?.stages[stage] ?? draft?.stages[0];
  const options = [
    { value: "new" as const, label: "New vehicle" },
    ...(draft ? [{ value: "replace" as const, label: `Replace ${draft.name}` }] : []),
    ...(draft && target && cad ? [{ value: "body" as const, label: `Body of ${target.name}` }] : []),
  ];
  const consequence: Record<Use, string> = {
    new: "Saved in the workspace and opened. Your other vehicles stay as they are.",
    replace: `Takes the place of everything in ${draft?.name} but its name, as one edit that can be undone. The file on disk changes when you save.`,
    body: `The model replaces the body of ${target?.name}. Its parts, motors and gimbal stay at their distance from the tail. This can be undone.`,
  };
  const accept = async () => {
    setBusy(true);
    try {
      if (use === "new") {
        if (!(await leaveVehicle())) return;
        const { id } = await api.vehicles.create({ ...spec, name: name.trim() || found.spec.name });
        refreshVehicles();
        await vehicle.open(id);
      } else if (use === "replace") vehicle.edit({ ...spec, name: draft!.name });
      else vehicle.edit(asBody(draft!, stage, cad!, present));
      if (cad) onSelect(`stages.${use === "body" ? stage : 0}.cad`);
      closeDialog();
    } catch (e) {
      toast.error("The vehicle was not created", e, spec);
    } finally {
      setBusy(false);
    }
  };
  return (
    <Dialog
      title={file.name}
      width={1080}
      flush
      onClose={closeDialog}
      footer={
        <div className={styles.footer}>
          <Button variant="quiet" onClick={onAgain}>
            Another file
          </Button>
          <span />
          <Button variant="quiet" onClick={closeDialog}>
            Cancel
          </Button>
          <Button busy={busy} disabled={error !== null && use !== "new"} onClick={() => void accept()}>
            {{ new: "Add the vehicle", replace: "Replace", body: "Use as the body" }[use]}
          </Button>
        </div>
      }
    >
      <div className={styles.review}>
        <Preview spec={spec} analysis={analysis} loading={loading} problem={error?.message ?? null} />
        <div className={styles.understood}>
          <div className={styles.facts}>
            {error && <Notice tone="danger">{error.message}</Notice>}
            <Facts spec={spec} analysis={analysis} stale={loading || error !== null} report={found.report} />
            {cad && <CadSettings model={cad} onChange={setCad} />}
            {!cad && <Configurations report={found.report} onChange={onConfiguration} />}
            {warnings.length > 0 && (
              <Section title="Please check" meta={String(warnings.length)}>
                <ul className={styles.warnings}>
                  {warnings.map((warning) => (
                    <li key={warning}>{sentence(warning)}</li>
                  ))}
                </ul>
              </Section>
            )}
            {report && (
              <Section title="What was detected">
                <CadFindings findings={report.findings} />
              </Section>
            )}
          </div>
          <div className={styles.use}>
            <h3 className="section">Bring it in as</h3>
            <Segmented label="What to do with it" options={options} value={use} onChange={setUse} />
            <p className={styles.hint}>{consequence[use]}</p>
            {use === "new" && <Field label="Name">{(id) => <TextField id={id} data-autofocus value={name} onChange={setName} />}</Field>}
          </div>
        </div>
      </div>
    </Dialog>
  );
}

function Preview({ spec, analysis, loading, problem }: { spec: VehicleSpec; analysis: Analysis | null; loading: boolean; problem: string | null }) {
  const { data: mesh, error } = useQuery(`import.mesh:${JSON.stringify(spec.stages)}`, () => loadMesh(spec));
  const shown = useKept(mesh);
  const framing = useMeshFraming(shown, "import");
  const motors = useMemo(() => (analysis ? motorsOf(spec, analysis.stations) : []), [spec, analysis]);
  if (error && !shown) return <EmptyState title="This cannot be built as it is">{problem ?? error.message}</EmptyState>;
  return (
    <div className={styles.preview}>
      <div className={styles.model}>
        <Viewer label="Preview of the imported vehicle" framing={framing}>
          {shown && <RocketModel mesh={shown} motors={motors} />}
          {(!shown || loading) && <span className={styles.working}>{shown ? "Updating" : "Drawing it"}</span>}
        </Viewer>
      </div>
      <div className={styles.side}>{shown && <SideView mesh={shown} analysis={analysis} />}</div>
    </div>
  );
}

/** What the file holds, in numbers that show at a glance whether it was understood. */
function Facts({ spec, analysis, stale, report }: { spec: VehicleSpec; analysis: Analysis | null; stale: boolean; report: Record<string, unknown> }) {
  const parts = spec.stages.reduce((n, s) => n + s.body.length + s.parts.length, 0);
  const source = report.source as { format?: string; creator?: string } | undefined;
  const mm = (metres: number, digits: number) => formatNumber(metres * 1000, digits);
  const rows: [string, ReactNode][] = [
    ...(source ? [["Written by", source.creator ?? (source.format === "Ember 1" ? "Ember 1, converted" : source.format)] as [string, ReactNode]] : []),
    ["Holds", [spec.stages.length > 1 && plural(spec.stages.length, "stage"), parts > 0 ? plural(parts, "component") : analysis && plural(analysis.items.length, "part"), analysis && analysis.motors.length > 0 && plural(analysis.motors.length, "motor")].filter(Boolean).join(", ") || NO_VALUE],
    ["Size", analysis ? `${mm(analysis.length, 4)} × ${mm(analysis.diameter, 3)} mm` : NO_VALUE],
    ["Mass", analysis ? `${mm(analysis.mass.total, 4)} g${analysis.mass.propellant > 0 ? `, ${mm(analysis.mass.propellant, 3)} g of it propellant` : ""}` : NO_VALUE],
    ["Static margin", analysis ? `${formatNumber(analysis.stability.loaded, 3)} cal` : NO_VALUE],
    ...(analysis?.motors.length ? [["Motor", [...new Set(analysis.motors.map((m) => m.name))].join(", ")] as [string, ReactNode]] : []),
  ];
  return (
    <dl className={styles.rows} data-stale={stale || undefined}>
      {rows.map(([label, value]) => (
        <div key={label}>
          <dt>{label}</dt>
          <dd className="num">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

/** OpenRocket designs hold several sets of motors and delays; a vehicle has one. */
function Configurations({ report, onChange }: { report: Record<string, unknown>; onChange: (name: string) => void }) {
  const names = (report.configurations as string[] | undefined) ?? [];
  if (names.length < 2) return null;
  return (
    <Field label="Flight configuration" help="The motors, delays and stages of this one are imported.">
      {(id) => <Select id={id} options={names.map((name) => ({ value: name, label: name.replace(/^\[|\]$/g, "") }))} value={(report.configuration as string | undefined) ?? null} onChange={onChange} />}
    </Field>
  );
}

/** What a file most often leaves open. */
function CadSettings({ model, onChange }: { model: CadModel; onChange: (model: CadModel) => void }) {
  const { data } = useMaterials();
  const materials = (data?.materials ?? []).map((m) => ({ value: m.name, label: humanize(m.name), hint: `${m.density} kg/m³` }));
  return (
    <div className={styles.settings}>
      <Field label="Nose points to">{(id) => <Select id={id} options={NOSE_DIRECTIONS} value={model.nose_direction} onChange={(nose_direction) => onChange({ ...model, nose_direction })} />}</Field>
      <Field label="Unit of the file">{(id) => <Select id={id} options={CAD_UNITS} value={unitOf(model.unit_scale)} onChange={(unit) => onChange({ ...model, unit_scale: unit ? Number(unit) : null })} />}</Field>
      <Field label="Made of" help="Single parts can be given another material or their weight afterwards.">
        {(id) => <Select id={id} options={materials} value={materialName(model.default_material)} onChange={(default_material) => onChange({ ...model, default_material })} />}
      </Field>
    </div>
  );
}
