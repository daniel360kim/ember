import { useMemo, useState } from "react";
import type { DispersionSpec } from "../api/specs";
import type { FieldError, JsonSchema } from "../api/types";
import { parameterGroup, parametersByGroup } from "../domain/parameters";
import { plural } from "../lib/format";
import { useParameters } from "../state/catalog";
import { Button, Dialog } from "../ui";
import type { WidgetProps, Widgets } from "./context";
import { DispersionControl } from "./DispersionControl";
import styles from "./form.module.css";
import { SchemaForm } from "./SchemaForm";

interface SpreadsProps {
  /** Any document with a `DispersionSpec`. */
  schema: JsonSchema;
  /** Path of the field in it. */
  at: string;
  value: DispersionSpec;
  onChange: (value: DispersionSpec) => void;
  errors?: readonly FieldError[];
  /** Groups of parameters that make a difference here; all by default. */
  groups?: readonly string[];
  /** How the values are drawn. */
  children: string;
}

const NONE: never[] = [];
const ENABLED = ["enabled"];

/** What varies between flights: a line that sums it up, and a button that opens the limits of every parameter. */
export function Spreads({ schema, at, value, onChange, errors = NONE, groups, children }: SpreadsProps) {
  const { data: parameters } = useParameters();
  const [editing, setEditing] = useState(false);
  const varied = Object.keys(value.parameters);
  const members = parametersByGroup((parameters ?? []).filter((p) => varied.includes(p.name)));
  const widgets = useMemo((): Widgets => {
    const Relevant = (props: WidgetProps<DispersionSpec["parameters"] | null>) => <DispersionControl {...props} expanded groups={groups} />;
    return { "DispersionSpec.parameters": { component: Relevant, block: "bare" } };
  }, [groups?.join()]);
  return (
    <div className={styles.spreads}>
      <div>
        <p>{varied.length === 0 ? "Nothing varies" : `${plural(varied.length, "parameter")} vary`}</p>
        <p className={styles.spreadGroups}>{varied.length === 0 ? "All flights will be the same." : members.map(([group, list]) => `${parameterGroup(group)} ${list.length}`).join(", ")}</p>
      </div>
      <Button size="sm" onClick={() => setEditing(true)}>
        Edit
      </Button>
      {editing && (
        <Dialog title="What varies between the flights" width={600} onClose={() => setEditing(false)} footer={<Button onClick={() => setEditing(false)}>Done</Button>}>
          <p className={styles.spreadGroups}>{children} Factors multiply, the others add.</p>
          <SchemaForm schema={schema} model="DispersionSpec" at={at} value={value} errors={errors} omit={ENABLED} widgets={widgets} onChange={onChange} />
        </Dialog>
      )}
    </div>
  );
}
