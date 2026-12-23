import { memo, useId, useState, type ReactNode } from "react";
import { cx } from "../lib/dom";
import { equal } from "../lib/equal";
import { pathKey, type Path } from "../lib/path";
import { ResetIcon, Select, tip, Toggle } from "../ui";
import { Block, BlockHeader, Messages } from "./Block";
import { named, useForm, type Choices } from "./context";
import { InlineControl, isInline, JsonControl } from "./controls";
import styles from "./form.module.css";
import { ItemsBlock, MapBlock, TableBlock, tableColumns } from "./lists"; // and back: lists contain fields
import { fieldDefault, newValue, switchVariant, variantOf, type Field, type Shape } from "./schema";

const NONE: never[] = [];

interface BodyProps {
  shape: Shape;
  value: unknown;
  path: Path;
  /** Default of the whole value, when an enclosing model gives one. */
  fallback?: unknown;
  omit?: readonly string[];
  lead?: readonly string[];
  /** The model whose field this is, to find choices for its entries. */
  model?: string;
}

/** What belongs below the heading of a value: the fields of an object, the entries of a list. */
export function ShapeBody({ shape, value, path, fallback, omit, lead, model = "" }: BodyProps) {
  const { change } = useForm();
  const id = useId();
  const set = (next: unknown) => change(path, next);
  switch (shape.kind) {
    case "object":
      return <ObjectFields shape={shape} value={value} path={path} fallback={fallback} omit={omit} lead={lead} />;
    case "union": {
      const variant = variantOf(shape, value);
      return variant ? <ShapeBody shape={variant.shape} value={value} path={path} fallback={fallback} /> : null;
    }
    case "list": {
      if (isInline(shape)) return <InlineControl shape={shape} value={value} onChange={set} path={path} id={id} invalid={false} />;
      const List = tableColumns(shape.item) ? TableBlock : ItemsBlock;
      return <List shape={shape} value={value as unknown[] | null} path={path} />;
    }
    case "map":
      if (shape.value.kind === "any") return <JsonControl shape={shape} value={value} onChange={set} path={path} id={id} invalid={false} />;
      return <MapBlock shape={shape} value={value as Record<string, unknown> | null} path={path} model={model} />;
    default:
      return <InlineControl shape={shape} value={value} onChange={set} path={path} id={id} invalid={false} />;
  }
}

/** Fields of an object: those in `lead`, the others by group, and the advanced ones tucked away at the end. */
function ObjectFields({ shape, value, path, fallback, omit = NONE, lead = NONE }: BodyProps & { shape: Shape & { kind: "object" } }) {
  const { errors } = useForm();
  const [open, setOpen] = useState(false);
  const values = (value ?? {}) as Record<string, unknown>;
  const defaults = fallback as Record<string, unknown> | undefined;
  const fields = shape.fields.filter((f) => f.shape.kind !== "constant" && f.name !== "schema" && !omit.includes(f.name));
  const first = lead.flatMap((name) => fields.find((f) => f.name === name) ?? []);
  const rest = fields.filter((f) => !first.includes(f));
  const advanced = rest.filter((f) => f.advanced);
  const defaultOf = (field: Field) => defaults?.[field.name] ?? fieldDefault(field);
  const changed = advanced.filter((f) => values[f.name] !== undefined && !equal(values[f.name], defaultOf(f))).length;
  const failing = advanced.reduce((n, f) => n + errors.under(pathKey([...path, f.name])), 0);
  const showAdvanced = open || failing > 0;
  const row = (field: Field) => <FieldRow key={field.name} field={field} model={shape.model} value={values[field.name]} parent={path} fallback={defaultOf(field)} />;
  return (
    <div className={styles.fields}>
      {first.map(row)}
      {byGroup(rest.filter((f) => !f.advanced)).map(([group, members]) => (
        <div key={group}>
          {group && <h4 className={cx("section", styles.groupTitle)}>{group}</h4>}
          {members.map(row)}
        </div>
      ))}
      {advanced.length > 0 && (
        <div>
          <BlockHeader title="Advanced" quiet meta={changed ? `${changed} changed` : undefined} errors={failing} open={showAdvanced} onToggle={() => setOpen(!showAdvanced)} />
          {showAdvanced && advanced.map(row)}
        </div>
      )}
    </div>
  );
}

/** Fields without a group come first, then the shape of the thing, then the rest in the order of the schema. */
function byGroup(fields: Field[]): [string, Field[]][] {
  const groups = new Map<string, Field[]>([["", []], ["Geometry", []]]);
  for (const field of fields) groups.set(field.group, [...(groups.get(field.group) ?? []), field]);
  return [...groups].filter(([, members]) => members.length > 0);
}

interface FieldRowProps {
  field: Field;
  /** Model the field belongs to. */
  model: string;
  value: unknown;
  /** Path of the object the field belongs to. */
  parent: Path;
  fallback: unknown;
  /** Offered values, when they do not come from `choices`. */
  options?: Choices[string];
  /** Takes the place of the button that restores the default. */
  trailing?: ReactNode;
}

/** One field: label, control, help, error and the way back to the default. */
export const FieldRow = memo(
  function FieldRow({ field, model, value: given, parent, fallback, options: offered, trailing }: FieldRowProps) {
    const { change, errors, widgets, choices, labels } = useForm();
    const id = useId();
    const { shape } = field;
    const label = named(labels, model, field.name) ?? field.label;
    // A description may say no more than the label.
    const help = field.help.toLowerCase() === label.toLowerCase() ? "" : field.help;
    const path = [...parent, field.name];
    const key = pathKey(path);
    // A document written by hand may leave out what has a default.
    const value = given === undefined ? fallback : given;
    const messages = errors.at(key);
    // Names are always one's own; marking them as changed says nothing.
    const changed = !field.required && field.name !== "name" && !equal(value, fallback);
    const set = (next: unknown) => change(path, next);
    const options = offered ?? named(choices, model, field.name);
    const props = { value, onChange: set, shape, path, id, invalid: messages.length > 0 };

    const row = (control: ReactNode) => (
      <div className={styles.row}>
        <label htmlFor={id} className={cx(styles.label, changed && styles.changed)} {...tip(help)}>
          {label}
        </label>
        <div className={styles.control}>
          {control}
          <Messages messages={messages} />
        </div>
        {trailing ?? (changed ? <ResetButton label={label} onClick={() => set(fallback)} /> : <span />)}
        <p className={styles.help}>{help}</p>
      </div>
    );
    const nested = (body: Shape, defaults?: unknown) => (
      <div className={styles.nested}>
        <ShapeBody shape={body} value={value} path={path} fallback={defaults} model={model} />
      </div>
    );

    const widget = named(widgets, model, field.name);
    if (widget) {
      const Custom = widget.component;
      if (!widget.block) return row(<Custom {...props} />);
      if (widget.block === "bare") {
        return (
          <>
            <Messages messages={messages} />
            <Custom {...props} />
          </>
        );
      }
      return (
        <Block title={label} help={help} errors={errors.under(key)} messages={messages}>
          <Custom {...props} />
        </Block>
      );
    }

    if (shape.kind === "union") {
      const variant = variantOf(shape, value);
      const simple = variant && !variant.tag && isInline(variant.shape);
      return (
        <>
          {row(
            <div className={styles.stack}>
              <VariantPicker shape={shape} value={value} onChange={set} id={id} invalid={props.invalid} names={options} />
              {simple && !(options && variant.shape.kind === "text") && <InlineControl {...props} id={`${id}-value`} shape={variant.shape} />}
            </div>,
          )}
          {variant && !simple && hasFields(variant.shape) && nested(variant.shape, variantOf(shape, fallback) === variant ? fallback : undefined)}
        </>
      );
    }

    const optional = shape.nullable && !["number", "text", "choice", "boolean"].includes(shape.kind);
    if (optional) {
      const on = value !== null;
      return (
        <>
          {row(<Toggle hideLabel label={label} checked={on} onChange={(yes) => set(yes ? newValue(shape) : null)} />)}
          {on && nested(shape)}
        </>
      );
    }
    if (isInline(shape)) return row(<InlineControl {...props} options={options} />);

    const count = shape.kind === "list" || shape.kind === "map" ? Object.keys(value ?? {}).length : null;
    return (
      <Block
        title={label}
        help={help}
        meta={count !== null ? String(count) : changed ? "changed" : undefined}
        errors={errors.under(key)}
        messages={messages}
        defaultOpen={shape.kind === "object" ? shape.fields.length <= 5 : count! > 0}
      >
        <ShapeBody shape={shape} value={value} path={path} fallback={fallback} model={model} />
      </Block>
    );
  },
  (a, b) =>
    a.field === b.field && a.model === b.model && a.value === b.value && a.options === b.options && a.trailing === b.trailing && pathKey(a.parent) === pathKey(b.parent) && equal(a.fallback, b.fallback),
);

interface VariantPickerProps {
  shape: Shape & { kind: "union" };
  value: unknown;
  onChange: (value: unknown) => void;
  id: string;
  invalid: boolean;
  /** Known names, when one of the variants is a name. They are listed next to the other variants. */
  names?: Choices[string];
}

/** Marks the entries that stand for a variant rather than a name; no name starts like this. */
const VARIANT = "\0";

/** Chooses the type of a value. Fields that the old and the new type share are kept. */
function VariantPicker({ shape, value, onChange, id, invalid, names }: VariantPickerProps) {
  const variant = variantOf(shape, value);
  const byName = names && shape.variants.some((v) => v.id === "text");
  const variants = byName ? shape.variants.filter((v) => v.id !== "text") : shape.variants;
  const options = [
    ...(shape.nullable ? [{ value: "", label: "None" }] : []),
    ...(byName ? names : []),
    ...variants.map((v) => ({ value: VARIANT + v.id, label: v.label, group: byName ? "Define here" : undefined })),
  ];
  const pick = (chosen: string) => {
    if (chosen === "") onChange(null);
    else if (chosen.startsWith(VARIANT)) onChange(switchVariant(shape.variants.find((v) => v.id === chosen.slice(VARIANT.length))!, value));
    else onChange(chosen);
  };
  const current = byName && typeof value === "string" ? value : variant ? VARIANT + variant.id : shape.nullable ? "" : null;
  return <Select id={id} options={options} value={current} onChange={pick} invalid={invalid} />;
}

const hasFields = (shape: Shape): boolean => shape.kind !== "object" || shape.fields.some((f) => f.shape.kind !== "constant");

function ResetButton({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <button type="button" className={styles.reset} aria-label={`Reset ${label} to its default`} {...tip("Back to the default")} onClick={onClick}>
      <ResetIcon size={12} />
    </button>
  );
}
