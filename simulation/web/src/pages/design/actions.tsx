import type { VehicleSpec } from "../../api/specs";
import { plural } from "../../lib/format";
import { isMac } from "../../lib/dom";
import { vehicle } from "../../state/vehicle";
import { ArrowDownIcon, ArrowUpIcon, CopyIcon, PencilIcon, toast, TrashIcon, type MenuEntry } from "../../ui";
import { askForName, openDialog } from "./design";
import { attach, canAttach, duplicate, partsOf, remove, reorder, whyKept, type Edit } from "./edits";
import type { PaletteItem, Site } from "./palette";
import { nameOf, placeOf } from "./places";

/** What can be done with a node of the component tree: in its menu, in the inspector and in the command palette. */

const DELETE_KEY = isMac ? "backspace" : "delete";

export interface NodeAction {
  id: "rename" | "duplicate" | "up" | "down" | "remove";
  label: string;
  icon: typeof CopyIcon;
  keys?: string;
  danger?: boolean;
  /** Why it cannot be done now. */
  blocked: string | null;
  run: () => void;
}

export function nodeActions(spec: VehicleSpec, path: string, apply: (edit: Edit | null) => void, select: (path: string) => void): NodeAction[] {
  const { kind, stage, index } = placeOf(path);
  if (kind === "vehicle" || kind === "cad_part") return [];
  const named = kind !== "gimbal" && kind !== "cad";
  const last = (spec.stages[stage]?.body.length ?? 0) - 1;
  return [
    ...(named ? [{ id: "rename" as const, label: "Rename", icon: PencilIcon, keys: "f2", blocked: null, run: () => (select(path), askForName()) }] : []),
    ...(named ? [{ id: "duplicate" as const, label: "Duplicate", icon: CopyIcon, keys: "mod+d", blocked: null, run: () => apply(duplicate(spec, path)) }] : []),
    ...(kind === "body"
      ? [
          { id: "up" as const, label: "Move towards the nose", icon: ArrowUpIcon, keys: "alt+arrowup", blocked: index === 0 ? "It is the foremost one" : null, run: () => apply(reorder(spec, path, index - 1)) },
          { id: "down" as const, label: "Move towards the tail", icon: ArrowDownIcon, keys: "alt+arrowdown", blocked: index === last ? "It is the aft-most one" : null, run: () => apply(reorder(spec, path, index + 1)) },
        ]
      : []),
    { id: "remove", label: "Remove", icon: TrashIcon, keys: DELETE_KEY, danger: true, blocked: whyKept(spec, path), run: () => removeNode(spec, path, apply) },
  ];
}

/** Adds something from the palette. A new motor mount goes on with the choice of its motor. */
export function addItem(item: PaletteItem, site: Site, apply: (edit: Edit) => void): void {
  const edit = item.add(site);
  apply(edit);
  if (item.id === "motor") openDialog({ kind: "motor", path: edit.path });
}

function removeNode(spec: VehicleSpec, path: string, apply: (edit: Edit) => void): void {
  const { kind, stage, index } = placeOf(path);
  const parts = kind === "body" ? partsOf(spec.stages[stage]!, index) : 0;
  const name = nameOf(spec, path);
  apply(remove(spec, path));
  // Losing what is inside may not be what was meant.
  if (parts > 0 || kind === "stage") toast.info(`Removed ${name}${parts ? ` with ${plural(parts, "part")}` : ""}`, { action: { label: "Undo", run: () => vehicle.undo() } });
}

/** Other components that a part could belong to. */
export function otherParents(spec: VehicleSpec, path: string): { path: string; name: string }[] {
  return spec.stages.flatMap((stage, s) => [
    ...(stage.cad ? [{ path: `stages.${s}.cad`, name: "the CAD model" }] : []),
    ...stage.body.map((c, i) => ({ path: `stages.${s}.body.${i}`, name: spec.stages.length > 1 ? `${c.name}, ${stage.name}` : c.name })),
  ]).filter((target) => canAttach(spec, path, target.path));
}

/** The same as a menu, with other parents for a part. */
export function nodeMenu(spec: VehicleSpec, path: string, apply: (edit: Edit | null) => void, select: (path: string) => void): MenuEntry[] {
  const actions = nodeActions(spec, path, apply, select);
  const targets = otherParents(spec, path);
  const item = ({ label, icon, keys, danger, blocked, run }: NodeAction): MenuEntry => ({ label, icon, keys, danger, disabled: blocked !== null, onSelect: run });
  return [
    ...actions.filter((a) => a.id !== "remove").map(item),
    ...(targets.length ? [{ heading: "Move to" }, ...targets.map((target) => ({ label: target.name, onSelect: () => apply(attach(spec, path, target.path)) }))] : []),
    ...(actions.length > 1 ? (["separator"] as const) : []),
    ...actions.filter((a) => a.id === "remove").map(item),
  ];
}
