import type { JsonSchema } from "../../api/types";
import type { VehicleSpec } from "../../api/specs";
import {
  ArrowRightIcon, ChartIcon, CopyIcon, CubeIcon, DesignIcon, DownloadIcon, FlameIcon, MotorIcon, PlusIcon, ResetIcon, TableIcon, UploadIcon, useCommands, type Command,
} from "../../ui";
import { addItem, nodeActions, otherParents } from "./actions";
import { openDialog, useDesign } from "./design";
import { attach, type Edit } from "./edits";
import { EXPORTS, exportVehicle, revertVehicle } from "./files";
import { iconOf } from "./kinds";
import { PALETTE, siteAt, type Surroundings } from "./palette";
import { nameOf } from "./places";

export type View = "model" | "mass" | "steering" | "cad" | "study";

interface DesignCommands {
  spec: VehicleSpec;
  schema: JsonSchema;
  selected: string;
  known: Surroundings;
  dirty: boolean;
  apply: (edit: Edit | null) => void;
  select: (path: string) => void;
  show: (view: View) => void;
}

/** Everything the page can do, for the command palette and the keyboard. */
export function useDesignCommands({ spec, schema, selected, known, dirty, apply, select, show }: DesignCommands): void {
  const section = "Design";
  const site = siteAt(spec, schema, selected, known);
  const name = nameOf(spec, selected);
  const { mount } = site;
  const components = spec.stages.flatMap((stage, s) =>
    (["body", "parts", "motors"] as const).flatMap((list) => stage[list].map((c, i): Command => ({ id: `design.select.${s}.${list}.${i}`, section: "Components", title: c.name, keywords: "select component", icon: iconOf(c), run: () => select(`stages.${s}.${list}.${i}`) }))),
  );
  useCommands([
    { id: "design.add", section, title: "Add a component", icon: PlusIcon, keys: "a", run: () => useDesign.setState({ adding: true }) },
    ...nodeActions(spec, selected, apply, select).map((a): Command => ({ id: `design.${a.id}`, section, title: `${a.label}: ${name}`, icon: a.icon, keys: a.keys, disabled: a.blocked !== null, run: a.run })),
    ...otherParents(spec, selected).map((parent): Command => ({ id: `design.move.${parent.path}`, section, title: `Move ${name} to ${parent.name}`, keywords: "attach parent", icon: ArrowRightIcon, run: () => apply(attach(spec, selected, parent.path)) })),
    ...(mount
      ? [
          { id: "design.motor", section, title: `Choose a motor for ${nameOf(spec, mount)}`, keywords: "engine thrustcurve", icon: MotorIcon, run: () => openDialog({ kind: "motor", path: mount }) },
          { id: "design.grain", section, title: `Design the grains of ${nameOf(spec, mount)}`, keywords: "motor propellant kn pressure", icon: FlameIcon, run: () => openDialog({ kind: "motor", path: mount, tab: "grain" }) },
        ]
      : []),
    { id: "design.model", section, title: "Show the model", icon: CubeIcon, run: () => show("model") },
    { id: "design.mass", section, title: "Show mass and balance", keywords: "weight cg table", icon: TableIcon, run: () => show("mass") },
    { id: "design.steering", section, title: "Show thrust vectoring", keywords: "gimbal tvc control authority gain", icon: ChartIcon, run: () => show("steering") },
    { id: "design.study", section, title: "Search better dimensions", keywords: "optimize design study fins apogee", icon: DesignIcon, run: () => show("study") },
    { id: "design.import", section, title: "Import a vehicle or CAD file", keywords: "openrocket ork step stl open", icon: UploadIcon, keys: "mod+o", run: () => openDialog({ kind: "import" }) },
    ...EXPORTS.map(({ format, label }): Command => ({ id: `design.export.${format}`, section, title: `Export: ${label}`, keywords: "download", icon: DownloadIcon, run: () => void exportVehicle(format) })),
    { id: "design.save-as", section, title: "Save as another vehicle", keywords: "copy duplicate", icon: CopyIcon, keys: "mod+shift+s", run: () => openDialog({ kind: "save-as" }) },
    { id: "design.revert", section, title: "Go back to the saved version", keywords: "discard reset", icon: ResetIcon, disabled: !dirty, run: revertVehicle },
    ...PALETTE.map((item): Command => ({ id: `design.add.${item.id}`, section: "Add", title: `Add: ${item.label}`, keywords: item.keywords, icon: item.icon, disabled: (item.blocked?.(site) ?? null) !== null, run: () => addItem(item, site, apply) })),
    ...components,
  ]);
}
