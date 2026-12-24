import { useMemo } from "react";
import type { FieldError, JsonSchema } from "../../../api/types";
import { SchemaForm, type Labels, type WidgetProps, type Widgets } from "../../../form";
import { Block } from "../../../form/Block";
import type { Choices } from "../../../form/context";
import { switchVariant } from "../../../form/schema";
import { useLatest } from "../../../lib/dom";
import { Select, type SelectOption } from "../../../ui";
import type { TrainingSetup } from "./training";

type Field = "task" | "algorithm";

interface VariantProps<F extends Field> {
  schema: JsonSchema;
  field: F;
  training: TrainingSetup;
  /** What the setup started from. */
  usual: TrainingSetup;
  errors: readonly FieldError[];
  onChange: (training: TrainingSetup) => void;
  options: readonly SelectOption<TrainingSetup[F]["type"]>[];
  /** Name of the settings of the chosen type in the schema. */
  model: string;
  /** Settings that people change first. The others are one click further away. */
  main: readonly string[];
  labels?: Labels;
  choices?: Choices;
  /** Changes the type. By default the settings that both have are kept. */
  onType?: (type: TrainingSetup[F]["type"]) => void;
}

/** A part of a training of which there are several types: the type, then its settings. */
export function Variant<F extends Field>({ schema, field, training, usual, errors, onChange, options, model, main, labels, choices, onType }: VariantProps<F>) {
  const value = training[field];
  const others = useMemo(() => Object.keys(schema.properties ?? {}).filter((name) => name !== field), [schema, field]);
  const latest = useLatest(onType);
  const choosable = onType !== undefined;
  const widgets = useMemo((): Widgets => ({ [`TrainingSpec.${field}`]: { component: (props: WidgetProps<TrainingSetup[F]>) => <TypeControl {...props} options={options} onType={choosable ? (type) => latest.current?.(type as TrainingSetup[F]["type"]) : undefined} /> } }), [field, options, latest, choosable]);
  const rest = Object.keys(schema.$defs?.[model]?.properties ?? {}).filter((name) => name !== "type" && !main.includes(name));
  // What is wrong with the choice itself stands next to it.
  const [ofType, ofSettings] = [errors.filter((e) => e.path === field), errors.filter((e) => e.path !== field)];
  // The first field is about the type alone. Its settings have marks of their own.
  const same = usual[field].type === value.type;
  const settings = (hidden: readonly string[]) => (
    <SchemaForm schema={schema} model={model} at={field} value={value} defaults={same ? usual[field] : undefined} errors={ofSettings} omit={hidden} lead={main} labels={labels} choices={choices} onChange={(next) => onChange({ ...training, [field]: next })} />
  );
  return (
    <>
      <SchemaForm schema={schema} value={training} defaults={same ? { ...usual, [field]: value } : usual} errors={ofType} omit={others} widgets={widgets} onChange={onChange} />
      {settings(rest)}
      {rest.length > 0 && (
        <Block title="Details" quiet defaultOpen={false} errors={ofSettings.filter((e) => rest.some((name) => e.path.startsWith(`${field}.${name}`))).length}>
          {settings(main)}
        </Block>
      )}
    </>
  );
}

interface TypeControlProps {
  options: readonly SelectOption<string>[];
  onType?: (type: string) => void;
}

function TypeControl<T extends { type: string }>({ value, onChange, shape, id, invalid, options, onType }: WidgetProps<T> & TypeControlProps) {
  if (shape.kind !== "union") return null;
  const change = (type: string) => onChange(switchVariant(shape.variants.find((v) => v.id === type)!, value) as T);
  return <Select id={id} options={options} value={value.type} invalid={invalid} onChange={onType ?? change} />;
}
