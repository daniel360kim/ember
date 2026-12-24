import { useState, type ReactNode } from "react";
import type { VehicleSpec } from "../../../api/specs";
import type { RunInfo } from "../../../api/types";
import { href, navigate } from "../../../app/router";
import { isSteered } from "../../../domain/controllers";
import { useVehicleParameters } from "../../../domain/parameters";
import { sentence } from "../../../lib/format";
import { useRun } from "../../../state/runs";
import { useVehicle, vehicle } from "../../../state/vehicle";
import { Button, Checkbox, CheckIcon, Dialog, tip, toast, useCommands } from "../../../ui";
import { usePage as useControl } from "../../control/page";
import { setMission, startFrom, useSetup as useFlight } from "../../fly/page";
import styles from "../calibrate.module.css";
import { AVERAGE_THRUST, estimatesOf, useCalibration, type Calibration, type CalibrationConfig, type ParameterEstimate } from "../calibration";
import { groupsOf, isIn, unknownLabel, type UnknownGroup } from "../unknowns";
import { listed, namedDifference } from "../words";
import { corrections, isLeft, lasting, missionWith, remainders, withoutCorrections } from "./takeover";
import { asSeenFrom, isOutdated, missingIn, withChanges } from "./vehicle";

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

/** "total impulse -4.7 %, gimbal zero +0.5° and -0.3°" */
function inShort(estimates: readonly ParameterEstimate[]): string {
  const parts = [...new Set(estimates.map((e) => e.parameter))].map((name) => estimates.filter((e) => e.parameter === name));
  return parts.map((own) => namedDifference(own.length > 1 ? own[0]!.parameter : own[0]!.name, own[0]!, own.map((e) => e.value))).join(", ");
}

/** "thrust", "gimbal zero": what some estimates are about. */
const namesOf = (estimates: readonly ParameterEstimate[]): string[] => [...new Set(estimates.map((e) => e.parameter))].map((name) => unknownLabel(name).toLowerCase());

function Ways({ run, result, onClose }: { run: RunInfo; result: Calibration; onClose: () => void }) {
  const draft = useVehicle((s) => s.draft)!;
  const parameters = useVehicleParameters();
  const flight = useFlight();
  const changes = result.vehicle ?? []; // older results do not say
  const found = lasting(result.parameters);
  const kept = asSeenFrom(draft, result);
  const open = kept.filter(isLeft);
  const homeless = namesOf(open.filter((e) => !changes.some((change) => change.parameters.includes(e.parameter))));
  const outdated = namesOf(found.filter((e) => isOutdated(draft, changes, e)));
  const ready = flight !== null && parameters !== null;
  const fly = (batch: boolean) => {
    const values = (batch ? remainders : corrections)(kept, parameters!);
    startFrom({ preset: null, name: `${run.name}, ${batch ? "what it leaves open" : "calibrated"}`, mission: missionWith(flight!.mission, draft, values, parameters!, batch) });
    navigate("fly");
  };
  return (
    <Dialog title="Use what was found" width={560} onClose={onClose} footer={<Button variant="quiet" onClick={onClose}>Close</Button>}>
      <div className={styles.ways}>
        <Way title="Fly the calibrated rocket" action={<Button data-autofocus disabled={!ready} onClick={() => fly(false)}>{open.length > 0 ? "Fly with these values" : "Fly it"}</Button>}>
          {open.length > 0 ? `Every flight is corrected by ${inShort(open)}.` : outdated.length > 0 ? "There is nothing left to correct flights by." : "All of it stands in the vehicle already, so there is nothing to correct."} Launch and weather stay as they are on the Fly page.
        </Way>
        <Way title="See what is still uncertain" action={<Button disabled={!ready} onClick={() => fly(true)}>Vary around them</Button>}>
          A batch of flights that vary around these values by as much as this log leaves open, and by the usual spreads in everything else.
        </Way>
        {isSteered(draft) && open.length > 0 && (
          <Way title="Try a controller on it" action={<Button onClick={() => (useControl.setState({ calibration: run.id }), navigate("control", [], { view: "try" }))}>Open the quick flights</Button>}>
            The quick flights of the Control page are corrected in the same way. The gains there were made for the rocket in the file, and here you see what they do to this one.
          </Way>
        )}
        {missingIn(draft, changes).length > 0 && <IntoVehicle draft={draft} result={result} found={found} onDone={onClose} />}
      </div>
      {outdated.length > 0 && (
        <p className={styles.hint}>
          Flights are not corrected by {listed(outdated)}. The vehicle says something else there by now than it did for this calibration, and what was found is relative to that.
        </p>
      )}
      {homeless.length > 0 && (
        <p className={styles.hint}>
          {sentence(listed(homeless))} {homeless.length > 1 ? "have" : "has"} no place in a vehicle file. That is for scales or a better drawing to settle.
        </p>
      )}
      {found.length < result.parameters.length && <p className={styles.hint}>What says something about that day only, such as the wind, is left out.</p>}
    </Dialog>
  );
}

function Way({ title, action, choice, children }: { title: string; action: ReactNode; choice?: ReactNode; children: ReactNode }) {
  return (
    <section>
      <h3>{title}</h3>
      <p>{children}</p>
      {action}
      {choice && <div className={styles.choice}>{choice}</div>}
    </section>
  );
}

/** Puts what the flight says about the rocket into its file, as one step to undo. */
function IntoVehicle({ draft, result, found, onDone }: { draft: VehicleSpec; result: Calibration; found: readonly ParameterEstimate[]; onDone: () => void }) {
  const flight = useFlight();
  const parameters = useVehicleParameters();
  const missing = missingIn(draft, result.vehicle!);
  const names = missing.flatMap((change) => change.parameters);
  const groups = groupsOf(names);
  const [left, setLeft] = useState<readonly string[]>([]);
  const chosen = missing.filter((change) => !groupsOf(change.parameters).some(({ id }) => left.includes(id)));
  const next = withChanges(draft, chosen);
  // Of the motor also what comes of it: the thrust, which is what the design page shows.
  const about = (group: UnknownGroup) => estimatesOf(result).filter(({ parameter }) => (isIn(group, parameter) && names.includes(parameter)) || (group.id === "motor" && parameter === AVERAGE_THRUST));
  const change = () => {
    vehicle.edit(next!);
    const moved = found.filter((e) => chosen.some((c) => c.parameters.includes(e.parameter)));
    const mission = withoutCorrections(flight!.mission, [corrections(moved, parameters!), remainders(moved, parameters!)]);
    if (mission !== flight!.mission) setMission(flight!, mission);
    onDone();
    toast.success(`${draft.name} is as this flight has shown it now`, {
      detail: `${mission === flight!.mission ? "" : "Flights are no longer corrected by it on the Fly page. "}The file on disk stays as it is until you save.`,
      action: { label: "Undo", run: () => (vehicle.undo(), setMission(flight!, flight!.mission)) },
    });
    location.hash = href("design");
  };
  const obstacle = next === null ? `${draft.name} has other motors or parts than the rocket of the calibration` : undefined;
  return (
    <Way
      title="Put them into the vehicle"
      action={
        <span {...tip(obstacle)}>
          <Button disabled={!flight || !parameters || !next || chosen.length === 0} onClick={change}>Change the vehicle</Button>
        </span>
      }
      choice={groups.map((group) => (
        <Checkbox
          key={group.id}
          label={`${group.title}: ${inShort(about(group))}`}
          checked={!left.includes(group.id)}
          onChange={(on) => setLeft(on ? left.filter((id) => id !== group.id) : [...left, group.id])}
        />
      ))}
    >
      Everything finds them there, without corrections: flights, searches and trainings, and the next calibration.
      {groups.some(({ id }) => id === "motor") && " The motor becomes a thrust curve. That is true of this one motor; the next one may be different."}
    </Way>
  );
}
