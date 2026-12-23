import type { CadModel } from "../../../api/specs";
import type { CadReport, FieldError, JsonSchema } from "../../../api/types";
import { SchemaForm, type WidgetProps } from "../../../form";
import { formatNumber, humanize } from "../../../lib/format";
import { useMaterials } from "../../../state/catalog";
import { Button, Field, IconButton, NumberField, Select, Toggle, UploadIcon } from "../../../ui";
import { CAD_UNITS, inheritedMaterial, isUsed, isWeighedElsewhere, materialName, NOSE_DIRECTIONS, setPart, unitOf, type KnownPart } from "../cad";
import { openDialog } from "../design";
import styles from "../design.module.css";
import { editAt, GRAMS } from "./fields";

const OMIT = ["part_materials", "part_masses", "ignore_parts"];
const LEAD = ["file", "nose_direction", "unit_scale", "default_material", "finish"];
const LABELS = { "CadModel.nose_direction": "Nose points to", "CadModel.unit_scale": "Unit of the file", "CadModel.default_material": "Material" };
const CHOICES = { "CadModel.nose_direction": NOSE_DIRECTIONS };

function FileControl({ value }: WidgetProps<string>) {
  return (
    <div className={styles.cadFile}>
      <span className="truncate">{value.split("/").at(-1)}</span>
      <IconButton size="sm" icon={UploadIcon} label="Read another file" onClick={() => openDialog({ kind: "import" })} />
    </div>
  );
}

function UnitControl({ id, value, onChange }: WidgetProps<number | null>) {
  const unit = unitOf(value);
  const options = CAD_UNITS.some((u) => u.value === unit) ? CAD_UNITS : [...CAD_UNITS, { value: unit, label: `${unit} m` }];
  return <Select id={id} options={options} value={unit} onChange={(next) => onChange(next ? Number(next) : null)} />;
}

const WIDGETS = { file: { component: FileControl }, unit_scale: { component: UnitControl } };

interface CadFormProps {
  schema: JsonSchema;
  path: string;
  model: CadModel;
  errors: readonly FieldError[];
  onShowParts: () => void;
}

/** How a CAD file is read. Its parts have a table of their own. */
export function CadForm({ schema, path, model, errors, onShowParts }: CadFormProps) {
  return (
    <>
      <SchemaForm key={path} schema={schema} model="CadModel" at={path} value={model} errors={errors} lead={LEAD} omit={OMIT} widgets={WIDGETS} choices={CHOICES} labels={LABELS} onChange={(next, field) => editAt(path, next, field)} />
      <div className={styles.steer}>
        <Button size="sm" onClick={onShowParts}>
          Show parts and what was detected
        </Button>
      </div>
    </>
  );
}

/** One part of a CAD model: what it is made of, or what it weighs. */
export function CadPartForm({ path, model, name, report, reading }: { path: string; model: CadModel; name: string; report: CadReport | null; reading: boolean }) {
  const { data } = useMaterials();
  const part: KnownPart = report?.parts.find((p) => p.name === name) ?? { name };
  const used = isUsed(model, part, reading || !report);
  const material = model.part_materials[name];
  const elsewhere = isWeighedElsewhere(model, part);
  const options = [{ value: "", label: humanize(inheritedMaterial(model, part)), hint: "not set for this part" }, ...(data?.materials ?? []).map((m) => ({ value: m.name, label: humanize(m.name), hint: `${m.density} kg/m³` }))];
  const set = (change: Parameters<typeof setPart>[2], field: string) => editAt(path, setPart(model, name, change), `${name}.${field}`);
  return (
    <div className={styles.cadPart}>
      {part.inside && part.inside.length > 0 && <p className={styles.hint}>In {part.inside.join(", in ")}</p>}
      <Toggle label="Counts for mass and aerodynamics" checked={used} onChange={(on) => set({ used: on }, "used")} />
      {used && (
        <>
          {!elsewhere && <Field label="Material">{(id) => <Select id={id} options={options} value={material === undefined ? "" : materialName(material)} onChange={(next) => set({ material: next || null }, "material")} />}</Field>}
          <Field label="Weighed mass" help={volumeOf(part.volume)}>
            {(id) => (
              <NumberField
                id={id} nullable min={0} value={model.part_masses[name] ?? null} meta={GRAMS}
                placeholder={part.mass === undefined || name in model.part_masses ? undefined : `${formatNumber(part.mass * 1000, 3)} ${elsewhere ? "given" : "computed"}`}
                onChange={(mass) => set({ mass }, "mass")}
              />
            )}
          </Field>
        </>
      )}
    </div>
  );
}

function volumeOf(volume: number | undefined): string | undefined {
  if (volume === undefined) return undefined;
  return volume > 0 ? `${formatNumber(volume * 1e6, 3)} cm³ of material` : "Its surface is open, so it has no volume and needs a weighed mass";
}
