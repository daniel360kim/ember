import { createContext, useContext, type ComponentType } from "react";
import type { Path } from "../lib/path";
import type { SelectOption } from "../ui/Select";
import type { ErrorMap } from "./errors";
import type { Shape } from "./schema";

/** What a control gets. `onChange` takes the new value of the field. */
export interface WidgetProps<V = unknown> {
  value: V;
  onChange: (value: V) => void;
  shape: Shape;
  path: Path;
  /** Connects the control to its label. */
  id: string;
  invalid: boolean;
  /** In a table: the unit stands in the heading. */
  hideUnit?: boolean;
}

export interface Widget {
  // The value type is known only to the widget; the form hands over whatever is in the document.
  component: ComponentType<WidgetProps<any>>;
  /** Takes the whole width below the label instead of the control column. "bare": without a label, where the page has said what it is. */
  block?: boolean | "bare";
}

/** Replacements for the standard control of a field, by "Model.field" or just "field". */
export type Widgets = Record<string, Widget>;

/** Values offered for a text field, or better words for those of a choice, by "Model.field" or "field". */
export type Choices = Record<string, readonly SelectOption<string>[]>;

/** Better names than those of the fields, by "Model.field" or "field". */
export type Labels = Record<string, string>;

export interface FormContext {
  change: (path: Path, value: unknown) => void;
  errors: ErrorMap;
  widgets: Widgets;
  choices: Choices;
  labels: Labels;
}

export const FormContextProvider = createContext<FormContext | null>(null);

export function useForm(): FormContext {
  const context = useContext(FormContextProvider);
  if (!context) throw new Error("form fields have to be placed inside a <SchemaForm>");
  return context;
}

/** Looks up "Model.field" first, then "field". */
export function named<T>(table: Record<string, T>, model: string, field: string): T | undefined {
  return table[`${model}.${field}`] ?? table[field];
}
