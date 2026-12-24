import { useCallback, useMemo } from "react";
import type { FieldError, JsonSchema } from "../api/types";
import { useLatest } from "../lib/dom";
import { formatAgo, humanize } from "../lib/format";
import { sentence } from "../lib/format";
import { pathKey, setIn, type Path } from "../lib/path";
import { useMaterials } from "../state/catalog";
import { useRunsStore } from "../state/runs";
import { Notice } from "../ui";
import { FormContextProvider, type Choices, type FormContext, type Labels, type Widgets } from "./context";
import { ColorControl } from "./controls";
import { DispersionControl } from "./DispersionControl";
import { ErrorMap } from "./errors";
import { ShapeBody } from "./fields";
import styles from "./form.module.css";
import { modelShape, shapeOf } from "./schema";

/** Controls that are better than what the schema alone suggests. Pages can add their own. */
const STANDARD_WIDGETS: Widgets = {
  color: { component: ColorControl },
  "DispersionSpec.parameters": { component: DispersionControl, block: true },
};

const NONE: never[] = [];
const NOTHING = {};
const ROOT: Path = [];

interface SchemaFormProps<T> {
  /** A document of GET /api/schemas. */
  schema: JsonSchema;
  /** Shows one model of the document, such as "FinSet", instead of the whole. */
  model?: string;
  value: T;
  /** Receives the edited copy and the dotted path of the field that changed. */
  onChange: (value: T, path: string) => void;
  /** Validation failures reported by the server, for the whole document. */
  errors?: readonly FieldError[];
  /** Where `value` sits in that document, e.g. "stages.0.parts.2". */
  at?: string;
  /** Top-level fields the page shows elsewhere or not at all. */
  omit?: readonly string[];
  /** Top-level fields to put first, in this order, whatever group they belong to and even if they are advanced. */
  lead?: readonly string[];
  /** Replaces the controls of single fields. */
  widgets?: Widgets;
  /** Options for text fields that name something, such as a parent component. */
  choices?: Choices;
  /** Labels that say more in this place than the names of the fields. */
  labels?: Labels;
  /** What counts as unchanged, and what a field is reset to, when that is not the default of the schema: a preset, for example. */
  defaults?: T;
}

/** Edits any document described by a JSON Schema of the server. The README lists its rules. */
export function SchemaForm<T>({ schema, model, value, onChange, errors = NONE, at = "", omit = NONE, lead = NONE, widgets = NOTHING, choices = NOTHING, labels = NOTHING, defaults }: SchemaFormProps<T>) {
  const shape = useMemo(() => (model ? modelShape(schema, model) : shapeOf(schema)), [schema, model]);
  const latest = useLatest({ value, onChange });
  const change = useCallback((path: Path, next: unknown) => latest.current.onChange(setIn(latest.current.value, path, next), pathKey(path)), [latest]);
  const materials = useMaterialChoices();
  const checkpoints = useCheckpointChoices();
  const errorMap = useMemo(() => new ErrorMap(errors, at, shape, value, omit), [errors, at, shape, value, omit]);
  const context = useMemo(
    (): FormContext => ({ change, errors: errorMap, widgets: { ...STANDARD_WIDGETS, ...widgets }, choices: { ...materials, ...checkpoints, ...choices }, labels }),
    [change, errorMap, widgets, choices, labels, materials, checkpoints],
  );
  const general = errorMap.at("");
  return (
    <FormContextProvider value={context}>
      <div className={styles.form}>
        {general.length > 0 && (
          <div className={styles.general}>
            <Notice tone="danger">
              {general.map((message) => (
                <p key={message}>{sentence(message)}</p>
              ))}
            </Notice>
          </div>
        )}
        <ShapeBody shape={shape} value={value} path={ROOT} fallback={defaults} omit={omit} lead={lead} />
      </div>
    </FormContextProvider>
  );
}

/** Fields that name a material of the library. */
function useMaterialChoices(): Choices {
  const { data } = useMaterials();
  return useMemo((): Choices => {
    const options = data?.materials.map((m) => ({ value: m.name, label: humanize(m.name), hint: `${m.density} kg/m³` }));
    return options ? { material: options, default_material: options, part_materials: options } : {};
  }, [data]);
}

/** Fields that take the id of a training run. */
function useCheckpointChoices(): Choices {
  // Progress reports change the run list all the time; only this much matters here.
  const listed = useRunsStore((s) => JSON.stringify(s.runs.filter((r) => r.kind === "train" && r.status !== "queued").map((r) => [r.id, r.name, r.created, r.vehicle ?? ""])));
  return useMemo(() => {
    const runs = JSON.parse(listed) as [id: string, name: string, created: string, vehicle: string][];
    const options = runs.map(([id, name, created, vehicle]) => ({ value: id, label: name, hint: [vehicle, formatAgo(created)].filter(Boolean).join(", ") }));
    return { "PolicySpec.checkpoint": options, "FirmwareSpec.policy": options, "TrainingSpec.init_from": options };
  }, [listed]);
}
