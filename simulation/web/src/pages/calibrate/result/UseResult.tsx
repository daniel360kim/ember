import { useState, type ReactNode } from "react";
import { api } from "../../../api/client";
import type { VehicleSpec } from "../../../api/specs";
import type { RunInfo } from "../../../api/types";
import { href, navigate } from "../../../app/router";
import { isSteered } from "../../../domain/controllers";
import { setIn } from "../../../lib/path";
import { useParameters } from "../../../state/catalog";
import { useRun } from "../../../state/runs";
import { useVehicle, vehicle } from "../../../state/vehicle";
import { Button, CheckIcon, Dialog, tip, toast, useCommands } from "../../../ui";
import { usePage as useControl } from "../../control/page";
import { startFrom, useSetup as useFlight } from "../../fly/page";
import styles from "../calibrate.module.css";
import { useCalibration, type Calibration, type CalibrationConfig, type ParameterEstimate } from "../calibration";
import { unknownLabel } from "../unknowns";
import { differenceText, listed } from "../words";
import { motorAsFlown, OF_THE_MOTOR } from "./motor";
import { corrections, lasting, missionWith, remainders } from "./takeover";

/** Takes what was found over into flights, or into the vehicle. */
export function UseResult({ run }: { run: RunInfo }) {
  const { detail } = useRun(run.id);
  const { data: result } = useCalibration(run);
  const [open, setOpen] = useState(false);
  const present = useVehicle((s) => s.draft?.name);
  const config = detail?.config as unknown as CalibrationConfig | undefined;
  const other = config && config.vehicle.name !== present ? `The calibration was about ${config.vehicle.name}` : null;
  const reason = !result || !config ? "There is no result yet" : (other ?? (lasting(result.parameters).length === 0 ? "What was found says something about that day only" : null));
  useCommands([{ id: "calibrate.use", section: "Calibrate", title: "Use what was found", icon: CheckIcon, disabled: reason !== null, run: () => setOpen(true) }]);
  return (
    <>
      <span {...tip(reason ?? undefined)}>
        <Button variant="primary" icon={CheckIcon} disabled={reason !== null} onClick={() => setOpen(true)}>
          Use what was found
        </Button>
      </span>
      {open && result && <Ways run={run} result={result} onClose={() => setOpen(false)} />}
    </>
  );
}

/** "thrust -4.7 % and drag +16 %" */
const inShort = (estimates: readonly ParameterEstimate[]): string => listed(estimates.map((e) => `${unknownLabel(e.name).toLowerCase()} ${differenceText(e, e.value)}`));

function Ways({ run, result, onClose }: { run: RunInfo; result: Calibration; onClose: () => void }) {
  const draft = useVehicle((s) => s.draft)!;
  const { data: parameters } = useParameters();
  const flight = useFlight();
  const kept = lasting(result.parameters);
  const left = result.parameters.length - kept.length;
  const motor = kept.filter((e) => OF_THE_MOTOR.includes(e.parameter));
  const ready = flight !== null && parameters !== null;
  const fly = (batch: boolean) => {
    const found = (batch ? remainders : corrections)(kept, parameters!);
    startFrom({ preset: null, name: `${run.name}, ${batch ? "what it leaves open" : "calibrated"}`, mission: missionWith(flight!.mission, draft, found, parameters!, batch) });
    navigate("fly");
  };
  return (
    <Dialog title="Use what was found" width={560} onClose={onClose} footer={<Button variant="quiet" onClick={onClose}>Close</Button>}>
      <div className={styles.ways}>
        <Way title="Fly the calibrated rocket" action={<Button data-autofocus disabled={!ready} onClick={() => fly(false)}>Fly with these values</Button>}>
          Every flight is corrected by {inShort(kept)}. Launch and weather stay as they are on the Fly page.
        </Way>
        <Way title="See what is still uncertain" action={<Button disabled={!ready} onClick={() => fly(true)}>Vary around them</Button>}>
          A batch of flights that vary around these values by as much as this log leaves open, and by the usual spreads in everything else.
        </Way>
        {isSteered(draft) && (
          <Way title="Try a controller on it" action={<Button onClick={() => (useControl.setState({ calibration: run.id }), navigate("control", [], { view: "try" }))}>Open the quick flights</Button>}>
            The quick flights of the Control page are corrected in the same way. The gains there were made for the rocket in the file, and here you see what they do to this one.
          </Way>
        )}
        {motor.length > 0 && (
          <Way title="Change the motor in the vehicle" action={<ChangeMotor draft={draft} estimates={motor} onDone={onClose} />}>
            The motor of {draft.name} becomes a thrust curve with {inShort(motor)}. That is true of this one motor; the next one may be different. Do not correct the thrust of flights as well, or it counts twice.
          </Way>
        )}
      </div>
      {left > 0 && <p className={styles.hint}>What says something about that day only, such as the wind, is left out.</p>}
    </Dialog>
  );
}

function Way({ title, action, children }: { title: string; action: ReactNode; children: ReactNode }) {
  return (
    <section>
      <h3>{title}</h3>
      <p>{children}</p>
      {action}
    </section>
  );
}

/** Puts what the flight says about the motor into every mount, as one step to undo. */
function ChangeMotor({ draft, estimates, onDone }: { draft: VehicleSpec; estimates: readonly ParameterEstimate[]; onDone: () => void }) {
  const [busy, setBusy] = useState(false);
  const change = async () => {
    setBusy(true);
    try {
      let next = draft;
      for (const [s, stage] of draft.stages.entries()) {
        for (const [m, mount] of stage.motors.entries()) next = setIn(next, ["stages", s, "motors", m, "motor"], motorAsFlown(await api.motors.resolve(mount.motor), estimates));
      }
      vehicle.edit(next);
      onDone();
      toast.success(`${draft.name} has the motor of this flight now`, { detail: "The file on disk stays as it is until you save.", action: { label: "Undo", run: () => vehicle.undo() } });
      location.hash = href("design");
    } catch (error) {
      toast.error("The motor was not changed", error);
      setBusy(false);
    }
  };
  return (
    <Button busy={busy} onClick={() => void change()}>
      Change the motor
    </Button>
  );
}
