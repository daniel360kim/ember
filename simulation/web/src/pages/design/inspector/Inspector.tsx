import { useMemo, type ReactNode } from "react";
import type { MotorMount, VehicleSpec } from "../../../api/specs";
import type { Analysis, BodyComponent, CadReport, FieldError, JsonSchema, Part } from "../../../api/types";
import { formatNumber } from "../../../lib/format";
import { CubeIcon, DesignIcon, GimbalIcon, IconButton, Menu, MoreIcon, Notice, Panel, StageIcon, type Icon } from "../../../ui";
import { nodeActions, nodeMenu } from "../actions";
import { cadPartNames } from "../design";
import styles from "../design.module.css";
import type { Edit } from "../edits";
import { iconOf, KINDS, typeOf } from "../kinds";
import type { Note } from "../notes";
import { PALETTE, siteAt } from "../palette";
import { cadNames, componentAt, nodeOf, placeOf, serverName } from "../places";
import { surroundings } from "../ComponentTree";
import { CadForm, CadPartForm } from "./CadForm";
import { ComponentForm } from "./ComponentForm";
import { InspectedProvider, type Inspected } from "./fields";
import { GimbalForm } from "./GimbalForm";
import { MotorForm } from "./MotorForm";
import { StageForm, VehicleForm } from "./VehicleForm";

interface InspectorProps {
  spec: VehicleSpec;
  schema: JsonSchema;
  analysis: Analysis | null;
  stale: boolean;
  reports: readonly (CadReport | null)[];
  errors: readonly FieldError[];
  notes: readonly Note[];
  selected: string;
  onSelect: (path: string) => void;
  onEdit: (edit: Edit | null) => void;
  /** Opens another view of the middle pane. */
  onShow: (view: "steering" | "cad") => void;
}

/** Everything that can be set about the selected node. */
export function Inspector({ spec, schema, analysis, stale, reports, errors, notes, selected, onSelect, onEdit, onShow }: InspectorProps) {
  const { kind, stage, index, name } = placeOf(selected);
  const component = componentAt(spec, selected);
  const inspected = useMemo((): Inspected => {
    const server = serverName(spec, selected);
    return {
      path: selected,
      line: analysis?.items.find((item) => item.name === server) ?? null,
      station: (server && analysis?.stations[server]) || null,
      cadParts: cadPartNames(spec, reports)[stage] ?? [],
    };
  }, [spec, selected, analysis, reports, stage]);

  // Mistakes elsewhere are shown where they are.
  const own = useMemo(() => errors.filter((e) => nodeOf(spec, e.path) === selected), [errors, spec, selected]);

  const heads: Record<typeof kind, () => { icon: Icon; label: string }> = {
    vehicle: () => ({ icon: DesignIcon, label: "Vehicle" }),
    stage: () => ({ icon: StageIcon, label: spec.stages.length > 1 ? `Stage ${stage + 1} of ${spec.stages.length}` : "Stage" }),
    body: () => ({ icon: iconOf(component!), label: KINDS[typeOf(component!)].label }),
    part: () => ({ icon: iconOf(component!), label: KINDS[typeOf(component!)].label }),
    motor: () => ({ icon: iconOf(component!), label: "Motor mount" }),
    gimbal: () => ({ icon: GimbalIcon, label: `Gimbal of ${spec.stages[stage]!.motors[index]!.name}` }),
    cad: () => ({ icon: CubeIcon, label: "CAD model" }),
    cad_part: () => ({ icon: CubeIcon, label: name }),
  };
  const mountPath = `stages.${stage}.motors.${index}`;
  const toGimbal = () => {
    if ((component as MotorMount).gimbal) onSelect(`${mountPath}.gimbal`);
    else onEdit(PALETTE.find((item) => item.id === "gimbal")!.add(siteAt(spec, schema, selected, surroundings(analysis))));
  };
  const forms: Record<typeof kind, () => ReactNode> = {
    vehicle: () => <VehicleForm schema={schema} value={spec} errors={own} />,
    stage: () => <StageForm schema={schema} value={spec.stages[stage]!} errors={own} index={stage} analysis={analysis} />,
    body: () => <ComponentForm schema={schema} path={selected} component={component as BodyComponent} errors={own} />,
    part: () => <ComponentForm schema={schema} path={selected} component={component as Part} errors={own} />,
    motor: () => <MotorForm schema={schema} path={selected} mount={component as MotorMount} analysis={analysis} errors={own} onGimbal={toGimbal} />,
    gimbal: () => <GimbalForm schema={schema} spec={spec} mountPath={mountPath} mount={spec.stages[stage]!.motors[index]!} analysis={analysis} errors={own} onShowSteering={() => onShow("steering")} />,
    cad: () => <CadForm schema={schema} path={selected} model={spec.stages[stage]!.cad!} errors={own} onShowParts={() => onShow("cad")} />,
    cad_part: () => <CadPartForm path={`stages.${stage}.cad`} model={spec.stages[stage]!.cad!} name={name} report={reports[stage] ?? null} reading={stale} />,
  };
  const { icon: IconShape, label } = heads[kind]();
  const cadLine = kind === "cad_part" ? analysis?.items.find((item) => item.name === cadNames(spec, stage, [name]).get(name)) : null;
  // Errors in fields are shown at the fields; what is left concerns the whole component.
  // Why a motor cannot be used is said where the motor would be.
  const shownNotes = notes.filter((note) => note.tone === "warn" && !(kind === "motor" && note.text.includes("has no motor: ")));
  return (
    <Panel
      title={
        <span className={styles.inspectorTitle}>
          <IconShape size={14} />
          <span className="truncate">{label}</span>
        </span>
      }
      actions={<Actions spec={spec} path={selected} onEdit={onEdit} onSelect={onSelect} />}
      className={styles.inspector}
    >
      <InspectedProvider value={inspected}>
        {shownNotes.length > 0 && (
          <div className={styles.notes}>
            {shownNotes.map((note) => (
              <Notice key={note.text} tone={note.tone}>
                {note.text}
              </Notice>
            ))}
          </div>
        )}
        {kind !== "gimbal" && <Facts line={inspected.line ?? cadLine ?? null} station={inspected.station} stale={stale} />}
        {forms[kind]()}
      </InspectedProvider>
    </Panel>
  );
}

function Actions({ spec, path, onEdit, onSelect }: { spec: VehicleSpec; path: string; onEdit: (edit: Edit | null) => void; onSelect: (path: string) => void }) {
  const quick = nodeActions(spec, path, onEdit, onSelect).filter((a) => a.id === "duplicate" || a.id === "remove");
  const menu = nodeMenu(spec, path, onEdit, onSelect);
  return (
    <>
      {quick.map(({ id, label, icon, keys, blocked, run }) => (
        <IconButton key={id} icon={icon} size="sm" label={blocked ?? label} keys={blocked ? undefined : keys} disabled={blocked !== null} onClick={run} />
      ))}
      {menu.length > 1 && <Menu align="end" trigger={<IconButton icon={MoreIcon} label="More actions" size="sm" />} items={menu} />}
    </>
  );
}

/** Mass and place of the component in the finished rocket. */
function Facts({ line, station, stale }: { line: Inspected["line"]; station: Inspected["station"]; stale: boolean }) {
  if (!line) return null;
  const mm = (metres: number) => formatNumber(metres * 1000, 4);
  return (
    <dl className={styles.facts} data-stale={stale || undefined}>
      <div>
        <dt>Mass</dt>
        <dd className="num">{formatNumber(line.mass * 1000, 4)} g</dd>
      </div>
      <div>
        <dt>CG</dt>
        <dd className="num">{mm(line.cg)} mm</dd>
      </div>
      {station && (
        <div>
          <dt>From the tail</dt>
          <dd className="num">
            {mm(station[0])} to {mm(station[1])} mm
          </dd>
        </div>
      )}
    </dl>
  );
}
