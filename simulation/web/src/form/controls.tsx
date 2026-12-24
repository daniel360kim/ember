import { useState } from "react";
import { humanize } from "../lib/format";
import { setIn } from "../lib/path";
import { displayUnit, parseQuantity, unitLabel, type UnitMeta } from "../lib/units";
import { NumberField, Segmented, Select, TextArea, TextField, Toggle, type SelectOption } from "../ui";
import { numberText, rangeProblem, type Range } from "../ui/number";
import fieldStyles from "../ui/field.module.css";
import type { WidgetProps } from "./context";
import styles from "./form.module.css";
import type { Shape } from "./schema";

/** Controls for values that fit on one line. */

export function NumberControl({ value, onChange, shape, id, invalid, hideUnit }: WidgetProps<number | null>) {
  if (shape.kind !== "number") return null;
  return (
    <NumberField
      id={id}
      value={value}
      onChange={onChange}
      meta={shape.meta}
      {...shape.range}
      nullable={shape.nullable}
      placeholder={shape.nullable ? "auto" : "required"}
      invalid={invalid}
      hideUnit={hideUnit}
    />
  );
}

const LONG_TEXT = /(^|\.)(description|comment)$/;

export function TextControl({ value, onChange, shape, path, id, invalid }: WidgetProps<string | null>) {
  const change = (text: string) => onChange(text === "" && shape.nullable ? null : text);
  const common = { id, value: value ?? "", onChange: change, invalid, undoable: true, placeholder: shape.nullable ? "none" : undefined };
  return LONG_TEXT.test(path.join(".")) ? <TextArea rows={2} {...common} /> : <TextField {...common} />;
}

/** Stands for null in a list of options. */
const NOTHING = "";

export function ChoiceControl({ value, onChange, shape, path, id, invalid, options }: WidgetProps<string | null> & { options?: readonly SelectOption<string>[] }) {
  const own = shape.kind === "choice" ? shape.options.map((o) => ({ value: o, label: humanize(o) })) : [];
  if (!options && !shape.nullable && own.length <= 3 && own.reduce((n, o) => n + o.label.length, 0) <= 17) {
    return <Segmented label={humanize(String(path.at(-1)))} options={own} value={value ?? ""} onChange={onChange} />;
  }
  const all = options ?? own;
  return (
    <Select
      id={id}
      options={shape.nullable ? [{ value: NOTHING, label: "None" }, ...all] : all}
      value={value ?? (shape.nullable ? NOTHING : null)}
      onChange={(v) => onChange(v === NOTHING && shape.nullable ? null : v)}
      invalid={invalid}
    />
  );
}

export function BooleanControl({ value, onChange, path }: WidgetProps<boolean>) {
  return <Toggle hideLabel label={humanize(String(path.at(-1)))} checked={value} onChange={onChange} />;
}

export function ColorControl({ value, onChange, id, invalid }: WidgetProps<string | null>) {
  const valid = value !== null && /^#[0-9a-f]{6}$/i.test(value);
  return (
    <div className={styles.color}>
      <span className={styles.swatch}>
        <input type="color" aria-label="Pick a colour" value={valid ? value : "#8b94a7"} onChange={(e) => onChange(e.target.value.toUpperCase())} />
      </span>
      <TextField id={id} mono clearable undoable placeholder="by type" value={value ?? ""} invalid={invalid || (value !== null && !valid)} onChange={(text) => onChange(text || null)} />
    </div>
  );
}

const AXES = ["x", "y", "z", "w"];

/** Fixed number of values side by side: coordinates, or a range from one to another. */
export function TupleControl({ value, onChange, shape, path, id, invalid }: WidgetProps<unknown[] | null>) {
  if (shape.kind !== "tuple") return null;
  const values = value ?? shape.items.map(() => null);
  const range = shape.items.length === 2 && !/xy$|positions/.test(path.join("."));
  return (
    <div className={styles.tuple} data-many={shape.items.length > 2 || undefined} data-range={range || undefined}>
      {shape.items.map((item, i) => (
        <div key={i}>
          {range ? i > 0 && <span>to</span> : <span>{AXES[i] ?? i + 1}</span>}
          <InlineControl shape={item} value={values[i]} onChange={(v) => onChange(setIn(values, [i], v))} path={[...path, i]} id={i === 0 ? id : `${id}-${i}`} invalid={invalid} hideUnit={range && i === 0} />
        </div>
      ))}
    </div>
  );
}

/** Reads "0, 0.3 0.8" and "0:2:10" (start:step:stop). Returns a message when it cannot. */
export function parseNumberList(text: string, meta: UnitMeta, range: Range): number[] | string {
  const values: number[] = [];
  for (const token of text.split(/[\s,;]+/).filter(Boolean)) {
    const parts = token.split(":").map((t) => parseQuantity(t, meta));
    if (parts.some((p) => p === null) || ![1, 3].includes(parts.length)) return `"${token}" is not a number or start:step:stop`;
    const [start, step, stop] = parts as [number, number, number];
    if (parts.length === 1) values.push(start);
    else {
      const count = Math.floor((stop - start) / step + 1e-9) + 1;
      if (!(count >= 1 && count <= 1000)) return `"${token}" does not reach its end`;
      for (let i = 0; i < count; i++) values.push(Number((start + i * step).toPrecision(12)));
    }
  }
  return values.map((v) => rangeProblem(v, range, meta)).find((problem) => problem !== null) ?? values;
}

export function NumberListControl({ value, onChange, shape, id, invalid }: WidgetProps<number[] | null>) {
  const [draft, setDraft] = useState<string | null>(null);
  if (shape.kind !== "list" || shape.item.kind !== "number") return null;
  const { meta, range } = shape.item;
  const stored = (value ?? []).map((v) => numberText(v, meta, 8)).join(", ");
  const parsed = draft === null ? null : parseNumberList(draft, meta, range);
  const problem = typeof parsed === "string" ? parsed : parsed && parsed.length < shape.min ? `At least ${shape.min} needed` : null;
  const unit = unitLabel(displayUnit(meta).unit);
  return (
    <>
      <div className={`${fieldStyles.frame} ${invalid || problem ? fieldStyles.invalid : ""}`}>
        <input
          id={id}
          className={`${fieldStyles.input} ${fieldStyles.mono}`}
          spellCheck={false}
          autoComplete="off"
          data-undoable
          placeholder="0.1, 0.3 or 0:0.1:0.9"
          value={draft ?? stored}
          onChange={(event) => {
            setDraft(event.target.value);
            const next = parseNumberList(event.target.value, meta, range);
            if (typeof next !== "string" && next.length >= shape.min) onChange(next);
          }}
          onBlur={() => !problem && setDraft(null)}
        />
        {unit && <span className={fieldStyles.unit}>{unit}</span>}
      </div>
      {problem && <p className={styles.error}>{problem}</p>}
    </>
  );
}

/** Any number of the given options, in the order they were switched on. */
export function ChipsControl({ value, onChange, shape, options }: WidgetProps<string[] | null> & { options?: readonly SelectOption<string>[] }) {
  if (shape.kind !== "list") return null;
  const all = options ?? (shape.item.kind === "choice" ? shape.item.options.map((o) => ({ value: o, label: humanize(o) })) : []);
  const chosen = value ?? [];
  return (
    <div className={styles.chips}>
      {all.map((option) => {
        const on = chosen.includes(option.value);
        return (
          <button key={option.value} type="button" className={styles.chip} aria-pressed={on} onClick={() => onChange(on ? chosen.filter((c) => c !== option.value) : [...chosen, option.value])}>
            {option.label}
          </button>
        );
      })}
    </div>
  );
}

export function TextListControl({ value, onChange, id, invalid }: WidgetProps<string[] | null>) {
  const [draft, setDraft] = useState<string | null>(null);
  return (
    <TextField
      id={id}
      undoable
      placeholder="separated by commas"
      invalid={invalid}
      value={draft ?? (value ?? []).join(", ")}
      onChange={(text) => {
        setDraft(text);
        onChange(text.split(",").map((t) => t.trim()).filter(Boolean));
      }}
      onBlur={() => setDraft(null)}
    />
  );
}

/** Free-form data as JSON. */
export function JsonControl({ value, onChange, id, invalid }: WidgetProps) {
  const [draft, setDraft] = useState<string | null>(null);
  const [problem, setProblem] = useState(false);
  return (
    <TextArea
      id={id}
      mono
      undoable
      rows={3}
      invalid={invalid || problem}
      value={draft ?? JSON.stringify(value ?? null, null, 1)}
      onChange={(text) => {
        setDraft(text);
        try {
          onChange(JSON.parse(text));
          setProblem(false);
        } catch {
          setProblem(true);
        }
      }}
      onBlur={() => !problem && setDraft(null)}
    />
  );
}

/** Whether a value of this shape is edited in the control column, next to its label. */
export function isInline(shape: Shape): boolean {
  switch (shape.kind) {
    case "number":
    case "text":
    case "choice":
    case "boolean":
      return true;
    case "tuple":
      return shape.items.length <= 4 && shape.items.every(isInline);
    case "list":
      return ["number", "choice", "text"].includes(shape.item.kind);
    default:
      return false;
  }
}

/** The standard control for an inline shape. */
export function InlineControl({ options, ...props }: WidgetProps<any> & { options?: readonly SelectOption<string>[] }) {
  switch (props.shape.kind) {
    case "number":
      return <NumberControl {...props} />;
    case "text":
      return options ? <ChoiceControl {...props} options={options} /> : <TextControl {...props} />;
    case "choice":
      return <ChoiceControl {...props} options={options} />;
    case "boolean":
      return <BooleanControl {...props} />;
    case "tuple":
      return <TupleControl {...props} />;
    case "list":
      if (props.shape.item.kind === "number") return <NumberListControl {...props} />;
      return options || props.shape.item.kind === "choice" ? <ChipsControl {...props} options={options} /> : <TextListControl {...props} />;
    default:
      return <JsonControl {...props} />;
  }
}
