import { useMemo, type DragEvent, type ReactNode } from "react";
import { navigate, useQueryParam, useRoute } from "../../app/router";
import type { VehicleSpec } from "../../api/specs";
import type { JsonSchema } from "../../api/types";
import { SideView } from "../../domain/SideView";
import { NoVehicle } from "../../domain/NoVehicle";
import { deleteVehicle } from "../../domain/vehicle";
import { useSchemas } from "../../state/catalog";
import { useRun } from "../../state/runs";
import { useVehicle, useVehicleMesh, vehicle } from "../../state/vehicle";
import {
  Button, ChevronDownIcon, CopyIcon, DownloadIcon, FlyIcon, IconButton, Menu, MoreIcon, Page, RedoIcon, ResetIcon, SplitPane, TabPanel, Tabs, TrashIcon, UndoIcon, UploadIcon, type Tab,
} from "../../ui";
import { hasPage } from "../registry";
import { addItem } from "./actions";
import { CadView } from "./CadView";
import { Checks, Problems } from "./Checks";
import { useDesignCommands, type View } from "./commands";
import { ComponentTree, surroundings } from "./ComponentTree";
import { cadPartNames, openDialog, useCadReports, useDesign } from "./design";
import styles from "./design.module.css";
import { EXPORTS, exportVehicle, revertVehicle } from "./files";
import { ImportDialog } from "./import/ImportDialog";
import { Inspector } from "./inspector/Inspector";
import { KeyFigures } from "./KeyFigures";
import { MassTable } from "./MassTable";
import { ModelView } from "./ModelView";
import { MotorDialog } from "./motors/MotorDialog";
import { notesOf } from "./notes";
import { PALETTE, siteAt } from "./palette";
import { componentAt, pathOfName, placeOf, serverName } from "./places";
import { SaveAsDialog } from "./SaveAsDialog";
import { useApply, useSelection } from "./selection";
import { SteeringView } from "./SteeringView";
import { Dimensions } from "./study/Dimensions";
import { OpenDesign } from "./study/OpenDesign";
import { StartStudy } from "./study/StartStudy";
import { StudyForm } from "./study/StudyForm";
import { StudyRun } from "./study/StudyRun";

/** Shape, inside, motor and gimbal of the current vehicle, and the search for better ones. */
export default function DesignPage() {
  const [run] = useRoute().args;
  const draft = useVehicle((s) => s.draft);
  const { data: schemas } = useSchemas();
  if (run) return <StudyPage id={run} spec={draft} />;
  return draft && schemas ? <Editor spec={draft} schema={schemas.vehicle} /> : <Closed />;
}

const tabsOf = (spec: VehicleSpec): Tab<View>[] => [
  { id: "model", label: "Model" },
  { id: "mass", label: "Mass and balance" },
  { id: "steering", label: "Thrust vectoring" },
  ...(spec.stages.some((stage) => stage.cad) ? [{ id: "cad" as const, label: "CAD parts" }] : []),
  { id: "study", label: "Design study" },
];

function Editor({ spec, schema }: { spec: VehicleSpec; schema: JsonSchema }) {
  const { dirty, analysis, analysing, errors, analysisError } = useVehicle();
  const { mesh } = useVehicleMesh();
  const reports = useCadReports(spec);
  const cadParts = useMemo(() => cadPartNames(spec, reports), [spec, reports]);
  const [selected, select] = useSelection();
  const apply = useApply(select);
  const [view, setView] = useQueryParam<View>("view", "model");
  const dialog = useDesign((s) => s.dialog);
  const notes = useMemo(() => notesOf(spec, analysis?.warnings ?? [], errors, analysisError, cadParts), [spec, analysis, errors, analysisError, cadParts]);
  const known = useMemo(() => surroundings(analysis), [analysis]);
  useDesignCommands({ spec, schema, selected, known, dirty, apply, select, show: setView });

  const marked = serverName(spec, selected);
  const pick = (name: string | null) => select(name === null ? "" : (pathOfName(spec, name, cadParts) ?? ""));
  const site = siteAt(spec, schema, selected, known);
  const candidate = site.mount && componentAt(spec, site.mount)!.name;
  const addSteering = () => addItem(PALETTE.find((item) => item.id === (candidate ? "gimbal" : "motor"))!, site, apply);

  const tabs = tabsOf(spec);
  const shown = tabs.find((tab) => tab.id === view)?.id ?? "model";
  const views: Record<View, () => ReactNode> = {
    model: () => <ModelView spec={spec} analysis={analysis} selected={marked} onSelect={pick} />,
    mass: () => <MassTable spec={spec} analysis={analysis} cadParts={cadParts} selected={selected} onSelect={select} />,
    steering: () => <SteeringView spec={spec} analysis={analysis} candidate={candidate} onAddGimbal={addSteering} />,
    cad: () => <CadView spec={spec} reports={reports} cadParts={cadParts} loading={analysing} selected={selected} onSelect={select} />,
    study: () => <Dimensions spec={spec} schema={schema} selected={selected} />,
  };
  const narrow = innerWidth < 1180;
  return (
    <Page title="Design" detail={<FileState />} actions={<Actions primary={shown === "study" && <StartStudy spec={spec} schema={schema} />} />}>
      <div className={styles.page} onDragOver={(event) => isFile(event) && event.preventDefault()} onDrop={dropFile}>
        <div className={styles.work}>
          <SplitPane id="design.tree" size={narrow ? 206 : 268} min={180} max={480}>
            <ComponentTree spec={spec} schema={schema} analysis={analysis} reports={reports} notes={notes} selected={selected} onSelect={select} onEdit={apply} />
            <SplitPane id="design.inspector" fixed="second" size={narrow ? 292 : 348} min={270} max={560}>
              <div className={styles.middle}>
                <div className={styles.tabs}>
                  <Tabs label="Views of the vehicle" tabs={tabs} active={shown} onChange={setView} />
                  <Checks spec={spec} notes={notes} onSelect={select} />
                </div>
                <TabPanel className={styles.stage} label={tabs.find((t) => t.id === shown)!.label}>
                  {views[shown]()}
                </TabPanel>
                <Problems spec={spec} notes={notes} onSelect={select} />
                <div className={styles.side}>{mesh && <SideView mesh={mesh} analysis={analysis} selected={marked} onSelect={pick} />}</div>
              </div>
              {shown === "study" ? (
                <StudyForm spec={spec} schema={schema} />
              ) : (
                <Inspector
                  spec={spec} schema={schema} analysis={analysis} stale={analysing} reports={reports} errors={errors} notes={notes.get(selected) ?? []}
                  selected={selected} onSelect={select} onEdit={apply} onShow={setView}
                />
              )}
            </SplitPane>
          </SplitPane>
        </div>
        {analysis && <KeyFigures analysis={analysis} steered={spec.stages.some((stage) => stage.motors.some((m) => m.gimbal))} />}
      </div>
      {dialog?.kind === "import" && <ImportDialog file={dialog.file} stage={placeOf(selected).stage} onSelect={select} />}
      {dialog?.kind === "save-as" && <SaveAsDialog spec={spec} onSaved={() => select(selected)} />}
      {dialog?.kind === "motor" && componentAt(spec, dialog.path) && <MotorDialog spec={spec} schema={schema} path={dialog.path} tab={dialog.tab} analysis={analysis} />}
    </Page>
  );
}

/** A study has the page to itself: the component tree and the inspector are about the open vehicle, which it only started from. */
function StudyPage({ id, spec }: { id: string; spec: VehicleSpec | null }) {
  const { info } = useRun(id);
  return (
    <Page title="Design" detail={spec && <FileState />} actions={info?.kind === "optimize" && <OpenDesign run={info} />}>
      <div className={styles.page}>
        {spec && (
          <div className={styles.tabs}>
            <Tabs label="Views of the vehicle" tabs={tabsOf(spec)} active="study" onChange={(view) => navigate("design", [], { view })} />
          </div>
        )}
        <TabPanel className={styles.stage} label="Design study">
          <StudyRun id={id} />
        </TabPanel>
      </div>
    </Page>
  );
}

const isFile = (event: DragEvent): boolean => event.dataTransfer.types.includes("Files");

/** A file dropped anywhere on the page is offered for import. */
function dropFile(event: DragEvent): void {
  const [file] = event.dataTransfer.files;
  if (!file || event.defaultPrevented) return;
  event.preventDefault();
  openDialog({ kind: "import", file });
}

function FileState() {
  const { id, dirty } = useVehicle();
  if (id === null) return "Not saved yet";
  return (
    <>
      <span className="num">{id}.yaml</span>
      {dirty && ", with unsaved changes"}
    </>
  );
}

/** `primary` takes the place of the button that leads to the Fly page. */
function Actions({ primary }: { primary: ReactNode }) {
  const id = useVehicle((s) => s.id);
  const name = useVehicle((s) => s.draft?.name ?? "");
  const dirty = useVehicle((s) => s.dirty);
  const undoable = useVehicle((s) => s.past.length > 0);
  const redoable = useVehicle((s) => s.future.length > 0);
  return (
    <>
      <IconButton icon={UndoIcon} label="Undo" keys="mod+z" disabled={!undoable} onClick={() => vehicle.undo()} />
      <IconButton icon={RedoIcon} label="Redo" keys="mod+shift+z" disabled={!redoable} onClick={() => vehicle.redo()} />
      <Button icon={UploadIcon} onClick={() => openDialog({ kind: "import" })}>
        Import
      </Button>
      <Menu
        align="end"
        trigger={
          <Button icon={DownloadIcon}>
            Export
            <ChevronDownIcon size={14} />
          </Button>
        }
        items={EXPORTS.map(({ format, label }) => ({ label, onSelect: () => void exportVehicle(format) }))}
      />
      <Menu
        align="end"
        trigger={<IconButton icon={MoreIcon} label="More about this vehicle" />}
        items={[
          { label: "Save as", icon: CopyIcon, keys: "mod+shift+s", onSelect: () => openDialog({ kind: "save-as" }) },
          { label: "Back to the saved version", icon: ResetIcon, disabled: !dirty || id === null, onSelect: revertVehicle },
          "separator",
          { label: "Delete the vehicle", icon: TrashIcon, danger: true, disabled: id === null, onSelect: () => void deleteVehicle(id!, name) },
        ]}
      />
      {primary ||
        (hasPage("fly") && (
          <Button variant="primary" icon={FlyIcon} onClick={() => navigate("fly")}>
            Fly
          </Button>
        ))}
    </>
  );
}

function Closed() {
  const dialog = useDesign((s) => s.dialog);
  const [, select] = useSelection();
  return (
    <Page title="Design">
      <div className={styles.page} onDragOver={(event) => isFile(event) && event.preventDefault()} onDrop={dropFile}>
        <NoVehicle
          actions={
            <Button icon={UploadIcon} onClick={() => openDialog({ kind: "import" })}>
              Import a file
            </Button>
          }
        >
          Start from an example, or bring a design from OpenRocket or a CAD program.
        </NoVehicle>
      </div>
      {dialog?.kind === "import" && <ImportDialog file={dialog.file} stage={0} onSelect={select} />}
    </Page>
  );
}
