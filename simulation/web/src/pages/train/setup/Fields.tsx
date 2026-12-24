import { useMemo } from "react";
import { SchemaForm, type Choices, type Labels, type Widgets } from "../../../form";
import type { PartOfSetup } from "./Task";

interface FieldsProps extends PartOfSetup {
  /** Settings to show, in this order. */
  names: readonly string[];
  labels?: Labels;
  choices?: Choices;
  widgets?: Widgets;
}

/** Some of the settings at the top of a training. */
export function Fields({ schema, training, usual, errors, onChange, names, labels, choices, widgets }: FieldsProps) {
  const omit = useMemo(() => Object.keys(schema.properties ?? {}).filter((name) => !names.includes(name)), [schema, names]);
  const own = useMemo(() => errors.filter((e) => names.includes(e.path)), [errors, names]);
  return <SchemaForm schema={schema} value={training} defaults={usual} errors={own} omit={omit} lead={names} labels={labels} choices={choices} widgets={widgets} onChange={onChange} />;
}
