import type { BodyComponent, FieldError, JsonSchema, Part } from "../../../api/types";
import { SchemaForm } from "../../../form";
import { hasOwnMass, KINDS, typeOf } from "../kinds";
import { COMPONENT_WIDGETS, editAt } from "./fields";

const LABELS = {
  trigger: "Opens", parent: "Attached to", placement: "Position", mass_override: "Weighed mass", cg_override: "Measured CG",
  "BodyTube.diameter": "Outer diameter", "InnerTube.diameter": "Outer diameter", "Bulkhead.inner_diameter": "Hole", "Bulkhead.count": "Number of rings",
  "FinSet.count": "Number of fins", "Protuberance.cd": "Drag coefficient", "Parachute.cd": "Drag coefficient", "Streamer.cd": "Drag coefficient", "Parachute.line_length": "Line length",
};

interface ComponentFormProps {
  schema: JsonSchema;
  path: string;
  component: BodyComponent | Part;
  errors: readonly FieldError[];
}

/** Dimensions, material and place of one component. */
export function ComponentForm({ schema, path, component, errors }: ComponentFormProps) {
  const { model, lead } = KINDS[typeOf(component)];
  // Parts with a mass of their own are weighed by changing that.
  const weighed = !hasOwnMass(component) || component.mass_override !== null;
  return (
    <SchemaForm
      key={path}
      schema={schema}
      model={model}
      at={path}
      value={component}
      errors={errors}
      lead={["name", ...lead, ...(weighed ? ["mass_override"] : [])]}
      omit={weighed ? undefined : UNWEIGHED}
      widgets={COMPONENT_WIDGETS}
      labels={LABELS}
      onChange={(next, field) => editAt(path, next, field)}
    />
  );
}

const UNWEIGHED = ["mass_override"];
