import { useMemo, useRef } from "react";
import type { MotorMount, VehicleSpec } from "../../api/specs";
import type { Analysis, CadReport, JsonSchema } from "../../api/types";
import { formatNumber, NO_VALUE } from "../../lib/format";
import { CubeIcon, DesignIcon, ErrorIcon, GimbalIcon, IconButton, Menu, MoreIcon, Panel, StageIcon, tip, TreeList, WarningIcon, type TreeNode } from "../../ui";
import { addItem, nodeMenu } from "./actions";
import { AddMenu } from "./AddMenu";
import { cadPartNames } from "./design";
import styles from "./design.module.css";
import { attach, canAttach, hostOf, reorder, type Edit } from "./edits";
import { iconOf } from "./kinds";
import type { Notes } from "./notes";
import type { Surroundings } from "./palette";
import { cadNames, serverName, type Component } from "./places";

interface ComponentTreeProps {
  spec: VehicleSpec;
  schema: JsonSchema;
  analysis: Analysis | null;
  reports: readonly (CadReport | null)[];
  notes: Notes;
  selected: string;
  onSelect: (path: string) => void;
  onEdit: (edit: Edit | null) => void;
}

/** Stages, the stack of each from nose to tail, and what is attached to every component. */
export function ComponentTree({ spec, schema, analysis, reports, notes, selected, onSelect, onEdit }: ComponentTreeProps) {
  const nodes = useMemo(() => treeOf(spec, analysis, reports, notes), [spec, analysis, reports, notes]);
  const known = useMemo(() => surroundings(analysis), [analysis]);
  const list = useRef<HTMLElement>(null);
  return (
    <Panel
      title="Components"
      flush
      className={styles.tree}
      actions={
        <AddMenu
          spec={spec}
          schema={schema}
          at={selected}
          known={known}
          onAdd={(item, site) => {
            list.current?.focus();
            addItem(item, site, onEdit);
          }}
        />
      }
    >
      <TreeList
        ref={list}
        label="Components"
        nodes={nodes}
        selected={selected}
        onSelect={onSelect}
        onMove={(path, index) => onEdit(reorder(spec, path, index))}
        accepts={(path, onto) => canAttach(spec, path, onto)}
        onMoveInto={(path, onto) => onEdit(attach(spec, path, onto))}
        actions={(node) => {
          const items = nodeMenu(spec, node.id, onEdit, onSelect);
          return items.length > 0 && <Menu align="end" trigger={<IconButton icon={MoreIcon} label="Rename, copy, move or remove" size="sm" />} items={items} />;
        }}
      />
    </Panel>
  );
}

/** What the palette needs to know for sensible sizes. */
export function surroundings(analysis: Analysis | null): Surroundings {
  return { motors: analysis?.motors ?? [], mass: analysis?.mass.dry ?? 0.7 };
}

/** How a motor is called in the vehicle. */
function motorName({ motor }: MotorMount): string {
  if (typeof motor === "string") return motor;
  return motor.kind === "file" ? (motor.designation ?? motor.path) : motor.name;
}

function treeOf(spec: VehicleSpec, analysis: Analysis | null, reports: readonly (CadReport | null)[], notes: Notes): TreeNode[] {
  const masses = new Map(analysis?.items.map((item) => [item.name, item.mass]));
  const massAt = (path: string): number | undefined => masses.get(serverName(spec, path) ?? "");
  const foreAt = (path: string): number => analysis?.stations[serverName(spec, path) ?? ""]?.[1] ?? 0;
  const grams = (mass: number | undefined) => (mass === undefined ? undefined : `${formatNumber(mass * 1000, 3)} g`);
  const label = (path: string, text: string) => <NodeLabel text={text} notes={notes.get(path)} />;
  const cadParts = cadPartNames(spec, reports);

  const leaf = (path: string, component: Component): TreeNode => ({ id: path, label: label(path, component.name), icon: iconOf(component), meta: grams(massAt(path)) });

  const stages = spec.stages.map((stage, s): TreeNode => {
    const parts = stage.parts
      .map((part, i) => ({ part, host: hostOf(stage, part), node: { ...leaf(`stages.${s}.parts.${i}`, part), detachable: true } }))
      .sort((a, b) => foreAt(b.node.id) - foreAt(a.node.id));
    const attached = (host: number) => parts.filter((p) => p.host === host).map((p) => p.node);
    const withChildren = (node: TreeNode, children: TreeNode[]): TreeNode => (children.length ? { ...node, children } : node);

    const body = stage.body.map((component, i) => withChildren({ ...leaf(`stages.${s}.body.${i}`, component), movable: true }, attached(i)));
    const cadPath = `stages.${s}.cad`;
    const names = cadNames(spec, s, cadParts[s]!);
    const cad = stage.cad && {
      id: cadPath, label: label(cadPath, stage.cad.file.split("/").at(-1)!), icon: CubeIcon,
      children: [
        ...cadParts[s]!.map((name): TreeNode => {
          const mass = masses.get(names.get(name)!);
          const out = stage.cad!.ignore_parts.includes(name) || (analysis !== null && reports[s] != null && mass === undefined);
          return { id: `${cadPath}.parts.${name}`, label: <NodeLabel text={name} notes={notes.get(`${cadPath}.parts.${name}`)} faint={out} />, icon: CubeIcon, meta: out ? "left out" : grams(mass) };
        }),
        ...attached(-1),
      ],
    };
    const motors = stage.motors.map((mount, i): TreeNode => {
      const path = `stages.${s}.motors.${i}`;
      const gimbal = mount.gimbal && { id: `${path}.gimbal`, label: label(`${path}.gimbal`, "gimbal"), icon: GimbalIcon, meta: mount.gimbal.limit_deg === null ? NO_VALUE : `${mount.gimbal.mount?.type === "polar" ? "polar " : ""}±${formatNumber(mount.gimbal.limit_deg)}°` };
      return withChildren({ ...leaf(path, mount), label: <NodeLabel text={mount.name} detail={motorName(mount)} notes={notes.get(path)} /> }, gimbal ? [gimbal] : []);
    });
    const lost = stage.cad ? [] : attached(-1); // their parent does not exist
    const children = [...body, ...(cad ? [cad] : []), ...lost, ...motors];
    const path = `stages.${s}`;
    const own = analysis && [...stage.body.map((_, i) => `${path}.body.${i}`), ...stage.parts.map((_, i) => `${path}.parts.${i}`), ...stage.motors.map((_, i) => `${path}.motors.${i}`)];
    const total = own?.reduce((sum, p) => sum + (massAt(p) ?? 0), 0) ?? 0;
    const solids = [...names.values()].reduce((sum, name) => sum + (masses.get(name) ?? 0), 0);
    return { id: path, label: label(path, stage.name), icon: StageIcon, meta: analysis ? grams(total + solids) : undefined, children };
  });
  return [{ id: "", label: label("", spec.name), icon: DesignIcon, meta: grams(analysis?.mass.total), children: stages }];
}

function NodeLabel({ text, detail, notes = [], faint }: { text: string; detail?: string; notes?: Notes extends ReadonlyMap<string, infer N> ? N : never; faint?: boolean }) {
  const worst = notes.find((n) => n.tone === "danger") ?? notes[0];
  const IconShape = worst?.tone === "danger" ? ErrorIcon : WarningIcon;
  return (
    <span className={styles.nodeLabel}>
      <span className={faint ? "truncate dim" : "truncate"}>
        {text || "unnamed"}
        {detail && <span className="dim"> {detail}</span>}
      </span>
      {worst && <IconShape size={13} className={styles[worst.tone]} aria-hidden={false} role="img" aria-label={worst.tone === "danger" ? "Error" : "Warning"} {...tip(notes.map((n) => n.text).join("\n"))} />}
    </span>
  );
}
