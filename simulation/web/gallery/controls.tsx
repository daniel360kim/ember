import { useState } from "react";
import * as ui from "../src/ui";
import type { Icon, TreeNode } from "../src/ui";
import { moveItem } from "../src/lib/path";
import { Block } from "./Block";
import styles from "./gallery.module.css";

const mm = { unit: "m", display_unit: "mm", display_scale: 1000 };
const {
  Badge, Button, Checkbox, DataTable, EmptyState, Field, FileDrop, IconButton, KeyHint, Menu, Notice, NumberField, Progress, Readout, ReadoutRow, SearchField, Section,
  Segmented, Select, Slider, SplitPane, StatusDot, Tabs, TextArea, TextField, toast, Toggle, TreeList, confirm,
} = ui;

const MOTORS = ["D12", "E12", "E16", "F15", "F32T", "F42T", "F50T", "F67W", "G40W", "G64W", "G74W", "G80T", "H100W", "H128W"].map((name, i) => ({
  value: name, label: name, hint: `${20 + i * 14} N s`, group: i < 4 ? "Estes" : "AeroTech",
}));

const ROWS = Array.from({ length: 2000 }, (_, i) => ({ id: `r${i}`, flight: i, apogee: 400 + 30 * Math.sin(i * 1.7), drift: i % 7 === 3 ? null : Math.abs(40 * Math.cos(i)), outcome: i % 11 ? "landed" : "lost control" }));

function useTree() {
  const [parts, setParts] = useState(["Flight computer", "Battery", "Main parachute", "TVC bulkhead"]);
  const nodes: TreeNode[] = [
    {
      id: "stage", label: "Sustainer", icon: ui.StageIcon, meta: "0.89 kg",
      children: [
        { id: "nose", label: "Nose cone", icon: ui.NoseConeIcon, meta: "101 g" },
        { id: "tube", label: "Airframe", icon: ui.TubeIcon, meta: "262 g", children: parts.map((p, i) => ({ id: p, label: p, icon: i === 2 ? ui.ParachuteIcon : ui.MassIcon, movable: true })) },
        { id: "motor", label: "Estes F15", icon: ui.MotorIcon, meta: "102 g" },
      ],
    },
  ];
  return { nodes, move: (id: string, index: number) => setParts((p) => moveItem(p, p.indexOf(id), index)) };
}

export function ControlsSection() {
  const [span, setSpan] = useState<number | null>(0.06);
  const [override, setOverride] = useState<number | null>(null);
  const [motor, setMotor] = useState("F15");
  const [mode, setMode] = useState<"rail" | "pad" | "free">("rail");
  const [tab, setTab] = useState("metrics");
  const [on, setOn] = useState(true);
  const [name, setName] = useState("Atlas");
  const [filter, setFilter] = useState("");
  const [speed, setSpeed] = useState(0.4);
  const [row, setRow] = useState<string | null>("r3");
  const [checked, setChecked] = useState(new Set(["r1", "r2"]));
  const [node, setNode] = useState("Battery");
  const tree = useTree();
  return (
    <>
      <Block title="Buttons">
        <div className={styles.row}>
          <Button variant="primary" icon={ui.PlayIcon}>Fly</Button>
          <Button icon={ui.DownloadIcon}>Export</Button>
          <Button variant="quiet">Cancel</Button>
          <Button variant="danger" icon={ui.TrashIcon}>Delete</Button>
          <Button busy>Saving</Button>
          <Button disabled>Disabled</Button>
          <Button variant="primary" disabled>Train</Button>
          <Button size="sm">Small</Button>
          <IconButton icon={ui.UndoIcon} label="Undo" keys="mod+z" />
          <IconButton icon={ui.XRayIcon} label="X-ray" active />
          <Menu
            trigger={<Button icon={ui.MoreIcon}>Menu</Button>}
            items={[
              { heading: "Fin set" },
              { label: "Duplicate", icon: ui.CopyIcon, keys: "mod+d", onSelect: () => toast.info("Duplicated") },
              { label: "Show label", checked: true, onSelect: () => {} },
              { label: "Move up", icon: ui.ArrowUpIcon, disabled: true, onSelect: () => {} },
              "separator",
              { label: "Delete", icon: ui.TrashIcon, danger: true, onSelect: () => void confirm({ title: "Delete the fins?", message: "This can be undone.", action: "Delete fins", danger: true }) },
            ]}
          />
          <KeyHint keys="mod+shift+z" />
        </div>
      </Block>
      <Block title="Inputs">
        <div className={styles.columns}>
          <Field label="Span" help="Exposed semi-span, body surface to tip">{(id) => <NumberField id={id} value={span} onChange={setSpan} meta={mm} min={0} minExclusive />}</Field>
          <Field label="Mass override">{(id) => <NumberField id={id} value={override} onChange={setOverride} nullable placeholder="computed" meta={{ unit: "kg", display_unit: "g", display_scale: 1000 }} min={0} />}</Field>
          <Field label="Sweep" error="Must be shorter than the root chord">{(id) => <NumberField id={id} value={0.2} onChange={() => {}} meta={mm} invalid />}</Field>
          <Field label="Name">{(id) => <TextField id={id} value={name} onChange={setName} />}</Field>
          <Field label="Motor">{(id) => <Select id={id} options={MOTORS} value={motor} onChange={setMotor} />}</Field>
          <Field label="Launch mode">{() => <Segmented label="Launch mode" options={[{ value: "rail", label: "Rail" }, { value: "pad", label: "Pad" }, { value: "free", label: "In flight" }]} value={mode} onChange={setMode} />}</Field>
          <Field label="Filter">{() => <SearchField value={filter} onChange={setFilter} placeholder="Name or kind" />}</Field>
          <Field label="Playback speed">{() => <Slider label="Speed" min={0} max={1} step={0.01} value={speed} onChange={setSpeed} marks={[{ value: 0.7, label: "Burnout" }]} />}</Field>
          <Toggle checked={on} onChange={setOn} label="Power on" />
          <Checkbox checked={on} onChange={setOn} label="Compare" />
          <Field label="Notes">{(id) => <TextArea id={id} value="Flew twice on F15." onChange={() => {}} />}</Field>
          <Field label="Disabled">{(id) => <TextField id={id} value="Not editable" disabled onChange={() => {}} />}</Field>
        </div>
      </Block>
      <Block title="Status">
        <ReadoutRow>
          <Readout label="Length" value="1.160" unit="m" />
          <Readout label="Static margin" value="1.84" unit="cal" status="ok" hint="Distance from CP to CG in body diameters" />
          <Readout label="Thrust to weight" value="1.62" delta="-0.08" status="warn" />
          <Readout label="Apogee" value="412.5" unit="m" stale />
          <Readout label="Success" value="97.2" unit="%" size="lg" />
        </ReadoutRow>
        <div className={styles.row} style={{ marginTop: 16 }}>
          <StatusDot tone="accent" pulse>Running</StatusDot>
          <StatusDot tone="ok">Done</StatusDot>
          <StatusDot tone="danger">Failed</StatusDot>
          <Badge>F15</Badge>
          <Badge tone="warn">3 warnings</Badge>
          <Badge tone="ember">Burning</Badge>
          <span style={{ width: 160 }}><Progress value={0.4} label="Progress" /></span>
          <span style={{ width: 160 }}><Progress value={null} label="Waiting" /></span>
        </div>
        <Notice tone="warn">The static margin is below one calibre.</Notice>
        <Notice tone="danger" actions={<Button size="sm">Show</Button>}>The vehicle is not valid.</Notice>
        <div className={styles.row} style={{ marginTop: 12 }}>
          <Button onClick={() => toast.success("Saved Atlas")}>Success toast</Button>
          <Button onClick={() => toast.error("The vehicle was not saved", new Error("The disk is full"))}>Error toast</Button>
        </div>
      </Block>
      <Block title="Tabs, table, tree">
        <Tabs label="Sections" active={tab} onChange={setTab} tabs={[{ id: "metrics", label: "Metrics" }, { id: "log", label: "Log", count: 12 }, { id: "files", label: "Files", disabled: true }]} />
        <div className={styles.box}>
          <SplitPane id="gallery" size={280}>
            {[
              <TreeList key="tree" label="Components" nodes={tree.nodes} selected={node} onSelect={setNode} onMove={tree.move} actions={() => <IconButton icon={ui.MoreIcon} label="More" size="sm" />} />,
              <DataTable
                key="table" label="Flights" rows={ROWS} rowKey={(r) => r.id} selected={row} onSelect={setRow} checked={checked} onCheckedChange={setChecked}
                columns={[
                  { id: "flight", header: "Flight", numeric: true, width: "80px", value: (r) => r.flight },
                  { id: "apogee", header: "Apogee (m)", numeric: true, value: (r) => r.apogee, cell: (r) => r.apogee.toFixed(1) },
                  { id: "drift", header: "Drift (m)", numeric: true, value: (r) => r.drift, cell: (r) => r.drift?.toFixed(1) ?? "—" },
                  { id: "outcome", header: "Outcome", value: (r) => r.outcome },
                ]}
              />,
            ]}
          </SplitPane>
        </div>
      </Block>
      <Block title="Section, empty state, file drop">
        <Section title="Geometry" meta="6 fields">Content</Section>
        <Section title="Advanced" meta="2 changed" defaultOpen={false}>Content</Section>
        <div className={styles.columns} style={{ marginTop: 16 }}>
          <EmptyState icon={ui.FlyIcon} title="No flights yet" actions={<Button variant="primary" icon={ui.PlayIcon}>Fly Atlas</Button>}>Fly the vehicle once to see its trajectory here.</EmptyState>
          <FileDrop accept={[".yaml", ".ork", ".step"]} label="Drop a rocket file here, or choose one" onFiles={(f) => toast.info(f[0]!.name)} />
        </div>
      </Block>
      <Block title="Icons">
        <div className={styles.icons}>
          {Object.entries(ui).filter(([key]) => key.endsWith("Icon")).map(([key, IconShape]) => {
            const Shape = IconShape as Icon;
            return <div key={key}><Shape size={20} /><span>{key.replace(/Icon$/, "")}</span></div>;
          })}
        </div>
      </Block>
    </>
  );
}
