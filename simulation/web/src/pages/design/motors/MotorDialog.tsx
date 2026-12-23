import { useMemo, useState } from "react";
import type { GrainMotor, MotorMount, VehicleSpec } from "../../../api/specs";
import type { Analysis, JsonSchema, MotorSummary } from "../../../api/types";
import { api } from "../../../api/client";
import { setIn } from "../../../lib/path";
import { equal } from "../../../lib/equal";
import { invalidate } from "../../../state/query";
import { useVehicle, vehicle } from "../../../state/vehicle";
import { Button, Dialog, TabPanel, Tabs, toast } from "../../../ui";
import { closeDialog, type MotorTab } from "../design";
import { componentAt } from "../places";
import { bayOf, restOf } from "./choose";
import { GrainDesigner } from "./GrainDesigner";
import { startingGrain } from "./grain";
import { MotorLibrary } from "./MotorLibrary";
import styles from "./motors.module.css";
import { OnlineMotors } from "./OnlineMotors";
import { useMotor } from "./useMotor";

const TABS = [
  { id: "library", label: "Library" },
  { id: "online", label: "ThrustCurve.org" },
  { id: "grain", label: "Grain design" },
] as const;

interface MotorDialogProps {
  spec: VehicleSpec;
  schema: JsonSchema;
  path: string;
  tab?: MotorTab;
  analysis: Analysis | null;
}

/** Chooses, downloads or designs the motor of a mount. Nothing changes until it is confirmed. */
export function MotorDialog({ spec, schema, path, tab: first, analysis }: MotorDialogProps) {
  const mount = componentAt(spec, path) as MotorMount;
  const [tab, setTab] = useState<MotorTab>(first ?? "library");
  const [chosen, setChosen] = useState<string | null>(typeof mount.motor === "string" ? mount.motor : null);
  const [found, setFound] = useState<MotorSummary | null>(null);
  const { data: current } = useMotor(mount.motor);
  const [grain, setGrain] = useState<GrainMotor | null>(typeof mount.motor === "object" && mount.motor.kind === "grain" ? mount.motor : null);
  const [grainWorks, setGrainWorks] = useState(false);
  const [busy, setBusy] = useState(false);
  const bay = useMemo(() => bayOf(spec, path, analysis), [spec, path, analysis]);
  const rest = useMemo(() => analysis && restOf(spec, path, analysis), [spec, path, analysis]);
  const design = useMemo(() => grain ?? startingGrain(schema, current, bay), [grain, schema, current, bay]);

  const use = (motor: MotorMount["motor"]) => {
    const { draft } = useVehicle.getState();
    if (draft && !equal(motor, mount.motor)) vehicle.edit(setIn(draft, [...path.split("."), "motor"], motor));
    closeDialog();
  };
  const download = async (motor: MotorSummary) => {
    setBusy(true);
    try {
      const saved = await api.motors.download(motor.id);
      invalidate("motors");
      use(saved.id);
      toast.success(`Downloaded ${saved.manufacturer} ${saved.name} into the library`);
    } catch (error) {
      toast.error("The motor could not be downloaded", error);
      setBusy(false);
    }
  };
  const confirm = {
    library: { label: "Use this motor", ready: chosen !== null, run: () => use(chosen!) },
    online: { label: "Download and use", ready: found !== null, run: () => void download(found!) },
    grain: { label: "Use this design", ready: grainWorks, run: () => use(design) },
  }[tab];
  return (
    <Dialog
      title={`Motor for ${mount.name}`}
      width={1120}
      flush
      onClose={closeDialog}
      footer={
        <>
          <Button variant="quiet" onClick={closeDialog}>
            Cancel
          </Button>
          <Button disabled={!confirm.ready} busy={busy} onClick={confirm.run}>
            {confirm.label}
          </Button>
        </>
      }
    >
      <Tabs className={styles.tabs} label="Where the motor comes from" tabs={TABS} active={tab} onChange={setTab} />
      <TabPanel className={styles.panel} label={TABS.find((t) => t.id === tab)!.label}>
        {tab === "library" && <MotorLibrary bay={bay} rest={rest} current={current} chosen={chosen} onChoose={setChosen} onUse={use} />}
        {tab === "online" && <OnlineMotors rest={rest} chosen={found} onChoose={setFound} />}
        {tab === "grain" && <GrainDesigner schema={schema} value={design} onChange={setGrain} onState={setGrainWorks} rest={rest} current={current} />}
      </TabPanel>
    </Dialog>
  );
}
