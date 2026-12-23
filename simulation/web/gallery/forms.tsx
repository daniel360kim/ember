import { useState } from "react";
import schemas from "../mock/fixtures/schemas.json";
import { VEHICLES } from "../mock/vehicles";
import type { FieldError, Schemas } from "../src/api/types";
import { emptyValue, modelShape, SchemaForm, shapeOf } from "../src/form";
import { getIn, setIn } from "../src/lib/path";
import { Button, Dialog, Select } from "../src/ui";
import { Block } from "./Block";

const all = schemas as unknown as Schemas;

const ERRORS: FieldError[] = [
  { path: "stages.0.parts.0.span", message: "Input should be greater than 0" },
  { path: "stages.0.parts.0.rotation_deg", message: "Must be a number" },
  { path: "stages.0.parts.0.nothing", message: "Extra inputs are not permitted" },
];

/** A document of one kind with all its defaults, edited in full width. */
function Whole() {
  const [name, setName] = useState<keyof Schemas>("training");
  const [values, setValues] = useState<Record<string, unknown>>({});
  const value = values[name] ?? emptyValue(shapeOf(all[name]));
  return (
    <>
      <Select aria-label="Document" options={(Object.keys(all) as (keyof Schemas)[]).map((k) => ({ value: k, label: k }))} value={name} onChange={setName} />
      <SchemaForm schema={all[name]} value={value} onChange={(v) => setValues({ ...values, [name]: v })} omit={OMIT} />
    </>
  );
}

const OMIT = ["vehicle"];

/** Lists and menus opened from a modal dialog have to work inside it. */
function InDialog() {
  const [open, setOpen] = useState(false);
  const [value, setValue] = useState(() => emptyValue(modelShape(all.mission, "EnvironmentSpec")));
  return (
    <>
      <Button onClick={() => setOpen(true)}>Edit the environment in a dialog</Button>
      {open && (
        <Dialog title="Environment" width={720} onClose={() => setOpen(false)} footer={<Button onClick={() => setOpen(false)}>Done</Button>}>
          <SchemaForm schema={all.mission} model="EnvironmentSpec" value={value} onChange={setValue} />
        </Dialog>
      )}
    </>
  );
}

export function FormsSection() {
  const [vehicle, setVehicle] = useState(VEHICLES.pathfinder!);
  const part = (path: (string | number)[], model: string) => (
    <div style={{ width: 340 }}>
      <SchemaForm schema={all.vehicle} model={model} at={path.join(".")} value={getIn(vehicle, path)} onChange={(v) => setVehicle(setIn(vehicle, path, v))} errors={ERRORS} />
    </div>
  );
  return (
    <>
      <Block title="Inspector width: fin set with errors, motor mount, whole stage">
        <div style={{ display: "flex", gap: 40, alignItems: "flex-start" }}>
          {part(["stages", 0, "parts", 0], "FinSet")}
          {part(["stages", 0, "motors", 0], "MotorMount")}
          {part(["stages", 0], "Stage")}
        </div>
      </Block>
      <Block title="Dialog">
        <InDialog />
      </Block>
      <Block title="Full width">
        <Whole />
      </Block>
    </>
  );
}
